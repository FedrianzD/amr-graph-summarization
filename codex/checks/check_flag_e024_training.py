"""Validate sentence-only supervision and the exact frozen E024 model."""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse
import torch
from torch_geometric.data import Batch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/liputan6"))
import train_flag_e024 as runner


class TrainingChecks(unittest.TestCase):
    def test_supervision_and_positions_exclude_document_and_amr_nodes(self):
        _, position, _ = runner.reference_functions(runner.REFERENCE)
        mapping = {"sentence_count": 2, "nodes": [
            {"index": 0, "type": "document"},
            {"index": 1, "type": "sentence", "sentence_index": 0},
            {"index": 2, "type": "sentence", "sentence_index": 1},
            {"index": 3, "type": "amr_concept", "sentence_index": 0},
        ]}
        graph = runner.make_graph(np.zeros((4, 768), np.float32), sparse.eye(4, dtype=np.uint8, format="csr"), mapping, [1], position)
        self.assertEqual(graph.sentence_mask.tolist(), [False, True, True, False])
        self.assertEqual(graph.y.tolist(), [0, 0, 1, 0])
        self.assertTrue(torch.equal(graph.x[[0, 3], 768:], torch.zeros((2, 16))))
        self.assertTrue(torch.equal(graph.x[[1, 2], 768:], position(2, 16)))
        logits = torch.tensor([100.0, 0.3, -0.2, -100.0], requires_grad=True)
        loss = runner.sentence_loss(logits, graph, torch.tensor(2.0))
        expected = torch.nn.functional.binary_cross_entropy_with_logits(logits[1:3], torch.tensor([0.0, 1.0]), pos_weight=torch.tensor(2.0))
        self.assertEqual(loss.item(), expected.item())
        loss.backward()
        self.assertEqual(logits.grad[[0, 3]].tolist(), [0, 0])
        batch = Batch.from_data_list([graph, graph])
        self.assertEqual(batch.sentence_mask.tolist(), [False, True, True, False] * 2)

    def test_model_matches_e024_parameter_count_and_trains_through_graph(self):
        scorer, position, _ = runner.reference_functions(runner.REFERENCE)
        config = runner.files.read_json(runner.REFERENCE / "config.json")
        model = scorer(**config["model"], variant="layernorm")
        self.assertEqual(sum(p.numel() for p in model.parameters()), 534273)
        mapping = {"sentence_count": 1, "nodes": [
            {"index": 0, "type": "document"}, {"index": 1, "type": "sentence", "sentence_index": 0},
            {"index": 2, "type": "amr_concept", "sentence_index": 0}]}
        adjacency = sparse.csr_matrix([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.uint8)
        graph = runner.make_graph(np.ones((3, 768), np.float32), adjacency, mapping, [0], position)
        logits = model(graph)
        self.assertEqual(logits.shape, (3,))
        runner.sentence_loss(logits, graph, torch.tensor(1.0)).backward()
        self.assertTrue(torch.isfinite(model.conv1.lin.weight.grad).all())
        self.assertGreater(model.conv1.lin.weight.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
