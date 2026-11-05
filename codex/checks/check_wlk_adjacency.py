"""Small independently calculable checks for WL sentence adjacency."""
import sys
import json
import sqlite3
import tempfile
import hashlib
import zipfile
import unittest
from pathlib import Path

import numpy as np
import penman
from penman.models.amr import model

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/liputan6"))
import build_wlk_adjacency as builder


def graph(text):
    return penman.decode(text, model=model)


class WLChecks(unittest.TestCase):
    def test_archive_order_and_content_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.npz"
            matrix = np.array([[0, 0.5], [0.5, 0]], dtype=np.float32)
            with zipfile.ZipFile(path, "w") as archive:
                for doc in ("1", "2"):
                    with archive.open(f"{doc}.npy", "w") as member:
                        np.lib.format.write_array(member, matrix, allow_pickle=False)
            records = [dict(doc_id=doc, sentence_count=2,
                            matrix_sha256=hashlib.sha256(matrix.tobytes()).hexdigest())
                       for doc in ("1", "2")]
            builder.verify_archive(path, ["1", "2"], records)
            with self.assertRaisesRegex(ValueError, "Serialized IDs/order"):
                builder.verify_archive(path, ["2", "1"], records[::-1])
            records[0]["matrix_sha256"] = "bad"
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                builder.verify_archive(path, ["1", "2"], records)

    def test_hand_calculated_histogram_kernel(self):
        # h=0: counts (alpha=2,beta=1) versus (alpha=1,beta=1).
        graphs = [graph("(a / alpha :r (b / alpha :r (c / beta)))"),
                  graph("(x / alpha :r (y / beta))")]
        self.assertAlmostEqual(float(builder.compute_wlk_adjacency(graphs, 0)[0, 1]), 3 / np.sqrt(10), places=6)

    def test_hand_calculated_refinement(self):
        # Same two concept labels but different roles: only the two depth-0
        # features overlap. Each graph has four unit-count features at h=1.
        graphs = [graph("(a / alpha :ARG0 (b / beta))"),
                  graph("(x / alpha :ARG1 (y / beta))")]
        self.assertAlmostEqual(float(builder.compute_wlk_adjacency(graphs, 1)[0, 1]), 0.5)
        self.assertAlmostEqual(float(builder.compute_wlk_adjacency(graphs, 2)[0, 1]), 1 / 3, places=6)

    def test_renaming_reordering_and_inverse_role_invariance(self):
        texts = ["(a / alpha :ARG0 (b / beta) :ARG1 (c / gamma))",
                 "(x / alpha :ARG1 (z / gamma) :ARG0 (y / beta))",
                 "(y / beta :ARG0-of (x / alpha :ARG1 (z / gamma)))"]
        a = builder.compute_wlk_adjacency([graph(t) for t in texts])
        np.testing.assert_array_equal(a, np.ones((3, 3), dtype=np.float32) - np.eye(3, dtype=np.float32))

    def test_direction_literals_and_disjoint_labels(self):
        graphs = [graph("(a / alpha :ARG0 (b / beta))"), graph("(b / beta :ARG0 (a / alpha))")]
        self.assertAlmostEqual(float(builder.compute_wlk_adjacency(graphs, 1)[0, 1]), 0.5)
        labels, edges = builder.graph_parts(graph('(a / alpha :op1 "alpha" :op2 "alpha" :wiki "A")'))
        self.assertEqual(len(labels), 4)
        self.assertEqual(len(edges), 3)
        self.assertEqual(labels[0], ("concept", "alpha"))
        self.assertEqual(labels[1], ("literal", '"alpha"'))
        a = builder.compute_wlk_adjacency([graph("(a / alpha)"), graph("(b / beta)")])
        np.testing.assert_array_equal(a, np.zeros((2, 2), dtype=np.float32))

    def test_reentrancy_singleton_and_invalid_input(self):
        labels, edges = builder.graph_parts(graph("(a / alpha :ARG0 (b / beta :ARG1 a))"))
        self.assertEqual((len(labels), len(edges)), (2, 2))
        np.testing.assert_array_equal(builder.compute_wlk_adjacency([graph("(a / alpha)")]), np.zeros((1, 1), dtype=np.float32))
        with self.assertRaises(ValueError):
            builder.compute_wlk_adjacency([])
        with self.assertRaises(ValueError):
            builder.compute_wlk_adjacency([graph("(a / alpha)")], -1)

    def test_sqlite_coverage_and_metadata_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "train").mkdir()
            (root / "train/1.json").write_text(json.dumps({"clean_article": [["one"], ["two"]]}))
            db = sqlite3.connect(root / "train.sqlite")
            db.executescript("CREATE TABLE storage_metadata(key TEXT, value TEXT);"
                             "INSERT INTO storage_metadata VALUES('schema_version','amr-documents-v1');"
                             "CREATE TABLE graphs(split TEXT,doc_id TEXT,sent_idx INTEGER,sentence_id TEXT,amr_penman TEXT);")
            db.execute("INSERT INTO graphs VALUES(?,?,?,?,?)", ("train", "1", 0, "1_0", "# ::id 1_0\n(a / alpha)"))
            db.commit()
            builder.init_worker(root, root, 2)
            try:
                with self.assertRaisesRegex(ValueError, "Incomplete sentence coverage"):
                    builder.build_document(("train", "1"))
                db.execute("INSERT INTO graphs VALUES(?,?,?,?,?)", ("train", "1", 1, "1_1", "# ::id wrong\n(b / alpha)"))
                db.commit()
                with self.assertRaisesRegex(ValueError, "matching metadata ID"):
                    builder.build_document(("train", "1"))
                db.execute("UPDATE graphs SET amr_penman=? WHERE sent_idx=1", ("# ::id 1_1\n(b / alpha)",))
                db.commit()
                doc_id, matrix, record = builder.build_document(("train", "1"))
                self.assertEqual((doc_id, record["sentence_count"]), ("1", 2))
                np.testing.assert_array_equal(matrix, np.array([[0, 1], [1, 0]], dtype=np.float32))
                with self.assertRaises(FileNotFoundError):
                    builder.build_document(("train", "2"))
            finally:
                for connection in builder.CONNECTIONS.values():
                    connection.close()
                db.close()


if __name__ == "__main__":
    unittest.main()
