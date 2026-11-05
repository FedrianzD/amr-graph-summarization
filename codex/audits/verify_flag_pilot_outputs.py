"""Independently verify every saved FLAG pilot matrix against node-map semantics."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/liputan6/flag_experimental_adjacency_top1000_factuality"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parent = json.loads((ROOT / "datasets/locks/liputan6_train_116663/split_manifest.json").read_text())
    manifest = json.loads((OUT / "split_manifest.json").read_text())
    report = json.loads((OUT / "build_report.json").read_text())
    lock = json.loads((OUT / "lock.json").read_text())
    assert len(manifest["train"]) == len(set(manifest["train"])) == 1000
    assert set(manifest["train"]) <= set(parent["train"])
    assert all(manifest[s] == parent[s] for s in ("dev", "test"))
    assert [r["doc_id"] for r in report["documents"]] == manifest["train"]
    assert digest(OUT / "split_manifest.json") == report["manifest_sha256"]
    assert digest(OUT / "lock.json") == report["lock_sha256"]
    assert len(list((OUT / "train").glob("*.npz"))) == 1000
    assert len(list((OUT / "train").glob("*.nodes.json"))) == 1000
    totals = Counter()
    for record, locked in zip(report["documents"], lock["documents"]):
        doc = record["doc_id"]
        matrix_path = OUT / "train" / f"{doc}.npz"
        map_path = OUT / "train" / f"{doc}.nodes.json"
        assert digest(matrix_path) == record["matrix_sha256"]
        assert digest(map_path) == record["node_map_sha256"]
        matrix = sparse.load_npz(matrix_path)
        mapping = json.loads(map_path.read_text(encoding="utf-8"))
        nodes = mapping["nodes"]
        assert len(nodes) == matrix.shape[0] == matrix.shape[1] == record["nodes"]
        assert matrix.dtype == np.uint8 and np.all(matrix.data == 1)
        assert (matrix != matrix.T).nnz == 0
        assert len({n["id"] for n in nodes}) == len(nodes)
        assert [n["index"] for n in nodes] == list(range(len(nodes)))
        n = locked["sentence_count"]
        assert mapping["sentence_count"] == record["sentences"] == n
        assert nodes[0]["type"] == "document"
        assert [nodes[k]["type"] for k in range(1, n + 1)] == ["sentence"] * n
        expected = {(0, k) for k in range(1, n + 1)}
        expected |= {(k, k + 1) for k in range(1, n)}
        for node in nodes[n + 1:]:
            expected.add((node["sentence_index"] + 1, node["index"]))
            totals[node["type"]] += 1
        for edge in mapping["amr_edges"]:
            u, v = edge["source"], edge["target"]
            assert nodes[u]["sentence_index"] == nodes[v]["sentence_index"] == edge["sentence_index"]
            expected.add((min(u, v), max(u, v)))
        rows, cols = matrix.nonzero()
        actual = {(int(u), int(v)) for u, v in zip(rows, cols) if u <= v}
        assert expected == actual, doc
        totals.update(documents=1, sentences=n, nodes=len(nodes), directed_edges=matrix.nnz,
                      source_self_loops=int(matrix.diagonal().sum()))
    audit = {"passed": True, "totals": dict(totals), "manifest_sha256": report["manifest_sha256"]}
    target = ROOT / "artifacts/flag_pilot_output_audit"
    target.mkdir(parents=True, exist_ok=True)
    (target / "report.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
