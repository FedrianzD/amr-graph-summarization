"""Check alignment ambiguity handling, feature row identity, and BERT pooling."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/liputan6"))
import align_flag_amr as aligner
import build_flag_bert_features as features
import refine_flag_alignments as refine


class FlagBertChecks(unittest.TestCase):
    def test_refinement_adds_supported_name_and_keeps_unsupported_value_unresolved(self):
        mapping = {"nodes": [
            {"index": 0, "type": "document"}, {"index": 1, "type": "sentence", "sentence_index": 0},
            {"index": 2, "type": "amr_concept", "sentence_index": 0, "label": "negara"},
            {"index": 3, "type": "amr_concept", "sentence_index": 0, "label": "nama"},
            {"index": 4, "type": "amr_literal", "sentence_index": 0, "label": '"England"'},
            {"index": 5, "type": "amr_literal", "sentence_index": 0, "label": '"RonPaul"'},
        ], "amr_edges": [{"source": 2, "target": 3, "role": ":name", "sentence_index": 0},
                          {"source": 3, "target": 4, "role": ":op1", "sentence_index": 0}]}
        data = {"doc_id": "example", "words": [["Inggris"]], "alignments": [
            {"node_index": i, "sentence_index": 0, "label": mapping["nodes"][i]["label"],
             "status": "unresolved", "word_indices": [], "aligned_words": []} for i in range(2, 6)]}
        changes = refine.refine_document(data, mapping)
        self.assertEqual(len(changes), 3)
        self.assertEqual([r["word_indices"] for r in data["alignments"]], [[0], [0], [0], []])
        self.assertEqual(data["alignments"][-1]["status"], "unresolved")

    def test_surface_is_whole_word_and_repetition_is_ambiguous(self):
        self.assertEqual(aligner.candidate_spans("ram", ["program", "ram", "ram"]), [[1], [2]])
        node = {"index": 2, "id": "x", "label": "ram", "type": "amr_concept"}
        result = aligner.align_sentence([node], [], 0, ["program", "ram", "ram"])[0]
        self.assertEqual(result["status"], "unresolved")
        self.assertEqual(result["word_indices"], [])

    def test_indonesian_stem_and_hallucinated_wiki(self):
        node = {"index": 2, "id": "x", "label": "beli-01", "type": "amr_concept"}
        result = aligner.align_sentence([node], [], 0, ["Budi", "membeli", "mobil"])[0]
        self.assertEqual(result["word_indices"], [1])
        self.assertEqual(result["method"], "unique_sastrawi_stem")
        self.assertEqual(aligner.candidate_spans("TampaBayFC", ["FC", "Twente"]), [])

    def test_structural_name_span(self):
        nodes = [
            {"index": 2, "id": "person", "label": "orang", "type": "amr_concept"},
            {"index": 3, "id": "name", "label": "nama", "type": "amr_concept"},
            {"index": 4, "id": "first", "label": '"Steve"', "type": "amr_literal"},
            {"index": 5, "id": "last", "label": '"McClaren"', "type": "amr_literal"},
        ]
        edges = [{"source": 2, "target": 3, "role": ":name"},
                 {"source": 3, "target": 4, "role": ":op1"},
                 {"source": 3, "target": 5, "role": ":op2"}]
        records = aligner.align_sentence(nodes, edges, 0, ["Steve", "McClaren", "datang"])
        self.assertEqual(records[0]["word_indices"], [0, 1])
        self.assertEqual(records[1]["word_indices"], [0, 1])

    def test_feature_rows_and_virtual_zeros(self):
        mapping = {"nodes": [
            {"index": 0, "type": "document"}, {"index": 1, "type": "sentence"},
            {"index": 2, "id": "node-a", "type": "amr_concept", "sentence_index": 0},
            {"index": 3, "id": "node-b", "type": "amr_literal", "sentence_index": 0},
        ]}
        alignment = {"alignments": [
            {"node_index": 2, "word_indices": [1], "status": "automatic"},
            {"node_index": 3, "word_indices": [0, 2], "status": "automatic"},
        ]}
        matrix = features.assemble_features(mapping, alignment, [np.array([[1, 2], [3, 4], [5, 6]])], 2)
        np.testing.assert_array_equal(matrix, [[0, 0], [0, 0], [3, 4], [3, 4]])
        alignment["alignments"][0]["status"] = "unresolved"
        with self.assertRaises(ValueError):
            features.assemble_features(mapping, alignment, [np.zeros((3, 2))], 2)

    def test_last_four_layer_sum_and_overlap_pooling(self):
        class Encoded(dict):
            def word_ids(self, index):
                return [[None, 0, 1, None], [None, 1, 2, None]][index]

        class Tokenizer:
            def __call__(self, *args, **kwargs):
                return Encoded(input_ids=torch.tensor([[99, 1, 2, 99], [99, 4, 8, 99]]),
                               attention_mask=torch.ones((2, 4)), overflow_to_sample_mapping=torch.tensor([0, 0]))

        class Model:
            config = SimpleNamespace(hidden_size=1, max_position_embeddings=4)

            def __call__(self, input_ids, **kwargs):
                return SimpleNamespace(hidden_states=tuple(input_ids.unsqueeze(-1).float() + layer for layer in range(5)))

        vectors, windows = features.encode_words([["a", "b", "c"]], Tokenizer(), Model(), "cpu", 1, 0)
        self.assertEqual(windows, 2)
        np.testing.assert_array_equal(vectors[0], [[14], [22], [42]])

    def test_validation_rejects_wrong_source_tokens_and_unresolved_nodes(self):
        mapping = {"doc_id": "doc", "nodes": [
            {"index": 2, "id": "a", "sentence_index": 0, "type": "amr_concept"}]}
        data = {"doc_id": "doc", "words": [["mobil"]], "alignments": [
            {"node_index": 2, "node_id": "a", "sentence_index": 0, "word_indices": [],
             "aligned_words": [], "status": "unresolved"}]}
        self.assertEqual(aligner.validate_document(data, mapping, [["mobil"]]), [2])
        with self.assertRaises(ValueError):
            aligner.validate_document(data, mapping, [["mobil"]], require_complete=True)
        with self.assertRaises(ValueError):
            aligner.validate_document(data, mapping, [["sepeda"]])


if __name__ == "__main__":
    unittest.main()
