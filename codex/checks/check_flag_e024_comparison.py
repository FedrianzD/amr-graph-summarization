"""Check paired-run initialization, original edge weights and frozen decoding."""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/liputan6"))
import run_flag_e024_comparison as runner
import train_flag_e024 as adapter


class PairedChecks(unittest.TestCase):
    def test_frozen_e024_decoder_uses_same_top2_trigram_policy(self):
        choose, _ = runner.decoder(adapter.REFERENCE)
        self.assertEqual(choose(torch.tensor([10.0, 9.0, 8.0]), ["a b c", "a b c d", "x y z"], 2, True), [0, 2])
        self.assertEqual(choose(torch.tensor([1.0, 1.0, 0.0]), ["a b c", "d e f", "x y z"], 2, True), [0, 1])

    def test_seed42_gives_identical_initial_weights_for_both_arms(self):
        model_class, _, _ = adapter.reference_functions(adapter.REFERENCE)
        config = adapter.files.read_json(adapter.REFERENCE / "config.json")
        torch.manual_seed(42)
        original = model_class(**config["model"], variant="layernorm")
        torch.manual_seed(42)
        hybrid = model_class(**config["model"], variant="layernorm")
        self.assertEqual(runner.state_hash(original), runner.state_hash(hybrid))
        self.assertEqual(sum(p.numel() for p in original.parameters()), 534273)

    def test_original_weighted_adjacency_and_sentence_positions_are_preserved(self):
        _, position, _ = adapter.reference_functions(adapter.REFERENCE)
        mapping = {"sentence_count": 2, "nodes": [
            {"index": j, "type": "sentence", "sentence_index": j} for j in range(2)]}
        adjacency = sparse.csr_matrix([[0, .25], [.25, 0]], dtype=np.float32)
        graph = adapter.make_graph(np.full((2, 768), 7, np.float32), adjacency, mapping, [1], position)
        self.assertEqual(graph.edge_weight.tolist(), [.25, .25])
        self.assertTrue(graph.sentence_mask.all())
        self.assertTrue(torch.equal(graph.x[:, :768], torch.full((2, 768), 7.0)))
        self.assertTrue(torch.equal(graph.x[:, 768:], position(2, 16)))
        self.assertEqual(graph.y.tolist(), [0, 1])


if __name__ == "__main__":
    unittest.main()
