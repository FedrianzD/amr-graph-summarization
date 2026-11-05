"""Scientific invariants for the fixed-cohort LEAD-bias study."""
import tempfile
import unittest
from pathlib import Path

import torch
from torch_geometric.data import Batch, Data

import core


def graph(n=3):
    return Data(x=torch.cat([torch.randn(n, 768), torch.ones(n, 16)], 1),
                edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]) if n == 3 else torch.empty((2, 0), dtype=torch.long),
                edge_weight=torch.ones(4) if n == 3 else torch.empty(0),
                sentence_mask=torch.ones(n, dtype=torch.bool), y=torch.zeros(n))


class StudyChecks(unittest.TestCase):
    def test_early_matches_frozen_model_and_parameter_count(self):
        original, _, _ = core.adapter.reference_functions(core.adapter.REFERENCE)
        frozen = original(input_dim=784, hidden=256, dropout=.3, variant="layernorm").eval()
        model = core.Scorer("early").eval()
        model.load_state_dict(frozen.state_dict(), strict=True)
        data = graph()
        self.assertTrue(torch.equal(model(data), frozen(data)))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 534273)

    def test_late_does_not_feed_position_into_gcn_or_skip(self):
        model = core.Scorer("late").eval()
        data = graph()
        x, position = model.prepare_features(data)
        self.assertEqual(x.shape[1], 768)
        captured = []
        handles = [module.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach().clone()))
                   for module in (model.conv1, model.skip)]
        first = model(data)
        data.x[:, 768:] = 9
        second = model(data)
        for handle in handles:
            handle.remove()
        self.assertTrue(torch.equal(captured[0], captured[2]))
        self.assertTrue(torch.equal(captured[1], captured[3]))
        self.assertFalse(torch.equal(first, second))
        self.assertEqual(model.head[0].in_features, 528)

    def test_none_ignores_explicit_position(self):
        model = core.Scorer("none").eval()
        data = graph()
        first = model(data)
        data.x[:, 768:] = 12
        self.assertTrue(torch.equal(first, model(data)))

    def test_position_dropout_is_per_document_unscaled_and_eval_disabled(self):
        model = core.Scorer("drop50").train()
        batch = Batch.from_data_list([graph() for _ in range(40)])
        torch.manual_seed(42)
        _, positions = model.prepare_features(batch)
        values = []
        for ordinal in range(40):
            rows = positions[batch.batch == ordinal]
            self.assertTrue(torch.equal(rows, rows[0].expand_as(rows)))
            values.append(float(rows[0, 0]))
        self.assertEqual(set(values), {0., 1.})
        model.eval()
        self.assertTrue(torch.equal(model.prepare_features(batch)[1], batch.x[:, 768:]))

    def test_non_sentence_positions_and_loss_mask(self):
        data = graph()
        data.sentence_mask[0] = False
        data.x[0, 768:] = 0
        model = core.Scorer("late")
        logits = model(data)
        loss = core.adapter.sentence_loss(logits, data, torch.tensor(2.))
        changed = logits.clone()
        changed[0] = 100
        self.assertEqual(loss.item(), core.adapter.sentence_loss(changed, data, torch.tensor(2.)).item())
        self.assertEqual(model.prepare_features(data)[1][0].sum().item(), 0)

    def test_cleaner_is_anchored_and_only_source_sentence_one(self):
        text = "Liputan6 . com , Jakarta : Pemerintah mengumumkan kebijakan ."
        self.assertEqual(core.clean_sentence(text, 0), "Pemerintah mengumumkan kebijakan .")
        self.assertEqual(core.clean_sentence(text, 1), text)
        for other in ("Liputan6.com, Bandung: Berita .", "Kata dia Liputan6.com, Jakarta: Berita .", "Liputan6.com, Jakarta:"):
            self.assertEqual(core.clean_sentence(other, 0), other)

    def test_decoder_ties_threshold_blocking_and_nonfinite(self):
        text = ["same three words", "same three words again", "a new fact"]
        self.assertEqual(core.select([3, 2, 1], text, True), [0, 2])
        self.assertEqual(core.select([3, 2, 1], text, False), [0, 1])
        self.assertEqual(core.select([3, 2, 1], text, True, 1), [0])
        self.assertEqual(core.select([-10], ["a"], True, 1), [0])
        self.assertEqual(core.select([0, 0, 0], ["a", "b", "c"], False), [0, 1])
        for value in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                core.select([value], ["a"], True)

    def test_threshold_tie_and_cleaner_do_not_change_selected_indices(self):
        self.assertEqual(core.threshold_from_means([.3, .4, .4]), .01)
        selected = core.select([1, 0], ["Liputan6.com, Jakarta: a", "b"], True)
        self.assertEqual(core.render(["Liputan6.com, Jakarta: a", "b"], selected, True), "a b")
        self.assertEqual(selected, [0, 1])

    def test_checksum_rejects_changed_or_missing_input(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input"
            path.write_text("first")
            expected = core.sha256(path)
            core.verify_file(path, expected)
            path.write_text("second")
            with self.assertRaises(ValueError):
                core.verify_file(path, expected)
            with self.assertRaises(FileNotFoundError):
                core.verify_file(Path(folder) / "absent", expected)

    def test_paired_bootstrap_averages_seeds_before_resampling_documents(self):
        interval = core.paired_seed_interval([[1, 0], [0, 1], [.5, .5]], replicates=30)
        self.assertEqual(interval, {"delta": .5, "low": .5, "high": .5})

    def test_configuration_selection_uses_tuning_and_prioritizes_control(self):
        import report
        candidates = [{"variant": "late", "cell": 1, "tuning": .5, "exploratory": .9},
                      {"variant": "none", "cell": 0, "tuning": .5, "exploratory": .1},
                      {"variant": "early", "cell": 0, "tuning": .5, "exploratory": 0}]
        self.assertEqual(report.choose_configuration(candidates)["variant"], "early")
        candidates[0]["tuning"] = .6
        self.assertEqual(report.choose_configuration(candidates)["variant"], "late")


if __name__ == "__main__":
    unittest.main()
