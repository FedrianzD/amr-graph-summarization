"""Check no-wiki graph remapping and hybrid BERT feature routing."""
import sys
import unittest
from pathlib import Path

import numpy as np
import penman
from penman.models.noop import NoOpModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/liputan6"))
import build_flag_adjacency as base
import build_flag_hybrid_bert_features as hybrid


class HybridChecks(unittest.TestCase):
    def test_wiki_occurrence_removed_but_equal_name_literal_retained(self):
        graph = penman.decode('(a / orang :wiki "Budi" :name (n / nama :op1 "Budi"))', model=NoOpModel())
        original, mapping = base.build_graph([graph], "example")
        result, filtered = hybrid.remove_wiki(mapping)
        wiki = next(n["index"] for n in mapping["nodes"] if n.get("role") == ":wiki")
        kept = [n["index"] for n in mapping["nodes"] if n["index"] != wiki]
        np.testing.assert_array_equal(result.toarray(), original[kept][:, kept].toarray())
        self.assertEqual(filtered["removed_source_node_indices"], [wiki])
        self.assertTrue(any(n.get("label") == '"Budi"' for n in filtered["nodes"]))
        self.assertFalse(any(e["role"] == ":wiki" for e in filtered["amr_edges"]))
        self.assertEqual([n["source_node_index"] for n in filtered["nodes"]], kept)

    def test_clean_label_senses_quotes_hyphens_and_numeric_polarity(self):
        self.assertEqual(hybrid.processed_label({"type": "amr_concept", "label": "punya-peran-org-91"}), "punya peran org")
        self.assertEqual(hybrid.processed_label({"type": "amr_literal", "label": '"nama_saya"'}), "nama saya")
        self.assertEqual(hybrid.processed_label({"type": "amr_literal", "label": '"-1"', "role": ":value"}), "-1")
        self.assertEqual(hybrid.processed_label({"type": "amr_literal", "label": "-", "role": ":polarity"}), "tidak")
        with self.assertRaises(ValueError):
            hybrid.processed_label({"type": "amr_literal", "label": '""', "id": "empty"})

    def test_accepted_alignment_uses_context_and_unresolved_uses_label(self):
        _, mapping = base.build_graph([penman.decode('(a / orang :wiki "bad" :name (n / nama :op1 "Budi"))')], "example")
        _, filtered = hybrid.remove_wiki(mapping)
        accepted = next(n["index"] for n in mapping["nodes"] if n.get("role") == ":op1")
        records = [{"node_index": n["index"], "node_id": n["id"], "status": "automatic" if n["index"] == accepted else "unresolved",
                    "word_indices": [0] if n["index"] == accepted else [], "aligned_words": ["Budi"] if n["index"] == accepted else [],
                    "method": "test"} for n in mapping["nodes"] if n["type"].startswith("amr_")]
        labels = {hybrid.processed_label(n): np.full(768, 4, np.float32)
                  for n in filtered["nodes"] if n["type"].startswith("amr_")}
        features, sources = hybrid.assemble(filtered, {"alignments": records}, [np.full((1, 768), 8, np.float32)], labels)
        for n, source in zip(filtered["nodes"], sources):
            expected = 0 if n["type"] in {"document", "sentence"} else (8 if n["source_node_index"] == accepted else 4)
            np.testing.assert_array_equal(features[n["index"]], np.full(768, expected))
            self.assertEqual(source["source_node_index"], n["source_node_index"])
        self.assertEqual(features.shape, (len(filtered["nodes"]), 768))

    def test_self_loop_and_nonwiki_edge_survive(self):
        _, mapping = base.build_graph([penman.decode('(a / alpha :ARG0 a :wiki (w / omega) :ARG1 w)', model=NoOpModel())], "example")
        matrix, filtered = hybrid.remove_wiki(mapping)
        self.assertEqual(matrix[2, 2], 1)
        self.assertEqual(matrix[2, 3], 1)
        self.assertEqual(filtered["removed_source_node_indices"], [])
        self.assertFalse(any(e["role"] == ":wiki" for e in filtered["amr_edges"]))


if __name__ == "__main__":
    unittest.main()
