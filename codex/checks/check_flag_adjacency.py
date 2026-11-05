"""Independent small-graph checks for the maintained FLAG adjacency builder."""
import importlib.util
import unittest
from pathlib import Path

import numpy as np
import penman
from penman.models.noop import NoOpModel

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("flag_builder", ROOT / "scripts/liputan6/build_flag_adjacency.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


class FlagAdjacencyChecks(unittest.TestCase):
    def test_paper_example_connectivity(self):
        graphs = [penman.decode("(a / alpha :ARG0 (b / beta))"),
                  penman.decode("(a / gamma :ARG1 (b / delta))")]
        matrix, mapping = builder.build_graph(graphs, "example")
        expected = np.array([
            [0, 1, 1, 0, 0, 0, 0],
            [1, 0, 1, 1, 1, 0, 0],
            [1, 1, 0, 0, 0, 1, 1],
            [0, 1, 0, 0, 1, 0, 0],
            [0, 1, 0, 1, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 1, 0, 0, 1, 0],
        ], dtype=np.uint8)
        np.testing.assert_array_equal(matrix.toarray(), expected)
        self.assertEqual(len({n["id"] for n in mapping["nodes"]}), 7)

    def test_reentrancy_and_literal_occurrences(self):
        graph = penman.decode('(a / alpha :ARG0 (b / beta :ARG1 a) :op1 "same" :op2 "same" :polarity -)', model=NoOpModel())
        matrix, mapping = builder.build_graph([graph], "example")
        self.assertEqual(matrix.shape, (7, 7))  # doc, sentence, 2 concepts, 3 literals
        self.assertEqual(matrix.nnz, 20)  # 10 distinct undirected edges
        self.assertEqual(len(mapping["amr_edges"]), 5)  # original roles retained
        literals = [n for n in mapping["nodes"] if n["type"] == "amr_literal"]
        self.assertEqual([n["label"] for n in literals], ['"same"', '"same"', '-'])
        self.assertEqual(len({n["id"] for n in literals}), 3)

    def test_single_node_sentence(self):
        matrix, _ = builder.build_graph([penman.decode("(a / alpha)")], "example")
        np.testing.assert_array_equal(matrix.toarray(), [[0, 1, 0], [1, 0, 1], [0, 1, 0]])

    def test_empty_document_and_preserved_source_self_loop(self):
        with self.assertRaises(ValueError):
            builder.build_graph([], "empty")
        matrix, mapping = builder.build_graph([penman.decode("(a / alpha :ARG0 a)")], "loop")
        np.testing.assert_array_equal(matrix.toarray(), [[0, 1, 0], [1, 0, 1], [0, 1, 1]])
        self.assertEqual(mapping["amr_edges"], [{"source": 2, "target": 2,
                                              "role": ":ARG0", "sentence_index": 0}])


if __name__ == "__main__":
    unittest.main()
