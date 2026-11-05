"""Verify the retained FLAG bundle without superseded intermediate outputs.

Checks file integrity, graph topology, feature routing, original article spans,
and cached label vectors. Does not re-encode sentence BERT features; those were
checked against word caches before the user-requested intermediate cleanup.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/liputan6/flag_experimental_no_wiki_hybrid_bert_top1000_factuality"
LOCK = ROOT / "datasets/locks/flag_experimental_adjacency_top1000_factuality"
SOURCE = ROOT / "data/liputan6/source/Liputan6/liputan6/liputan6_data/canonical/train"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    report = read(OUT / "bundle_manifest.json")
    manifest = read(OUT / "split_manifest.json")
    assert manifest == read(LOCK / "split_manifest.json")
    assert read(OUT / "cohort_lock.json") == read(LOCK / "lock.json")
    assert digest(OUT / "cohort_lock.json") == report["consumed_lock_sha256"]
    assert digest(OUT / "split_manifest.json") == report["consumed_manifest_sha256"]
    assert len(manifest["train"]) == len(set(manifest["train"])) == 1000
    assert [r["doc_id"] for r in report["documents"]] == manifest["train"]
    input_records = {r["doc_id"]: r for r in read(LOCK / "lock.json")["documents"]}
    for filename, expected in report["files_sha256"].items():
        assert digest(OUT / filename) == expected
    with np.load(OUT / "fallback_label_embeddings.npz", allow_pickle=False) as cache:
        labels, values = cache["labels"], cache["embeddings"]
    assert values.shape == (len(labels), 768) and values.dtype == np.float32
    assert np.isfinite(values).all() and len(set(labels)) == len(labels)
    label_vectors = dict(zip(labels, values))
    totals, used = Counter(), set()
    for record in report["documents"]:
        doc = record["doc_id"]
        paths = {"adjacency": OUT / "train" / f"{doc}.adjacency.npz",
                 "features": OUT / "train" / f"{doc}.features.npy",
                 "nodes": OUT / "train" / f"{doc}.nodes.json",
                 "feature_sources": OUT / "train" / f"{doc}.feature_sources.json"}
        for kind, path in paths.items():
            assert digest(path) == record["files_sha256"][kind]
        adjacency = sparse.load_npz(paths["adjacency"])
        features = np.load(paths["features"], allow_pickle=False)
        mapping = read(paths["nodes"])
        sources = read(paths["feature_sources"])["nodes"]
        nodes = mapping["nodes"]
        n, m = len(nodes), mapping["sentence_count"]
        assert features.shape == (n, 768) and features.dtype == np.float32
        assert adjacency.shape == (n, n) and adjacency.dtype == np.uint8
        assert np.isfinite(features).all() and np.all(adjacency.data == 1)
        assert (adjacency != adjacency.T).nnz == 0
        assert sparse.csgraph.connected_components(adjacency, directed=False, return_labels=False) == 1
        assert len(sources) == n == record["nodes"]
        assert [v["index"] for v in nodes] == list(range(n))
        assert len({v["id"] for v in nodes}) == n
        assert [v["source_node_index"] for v in nodes] == sorted({v["source_node_index"] for v in nodes})
        assert not any(v.get("role") == ":wiki" for v in nodes)
        assert not any(e["role"] == ":wiki" for e in mapping["amr_edges"])
        assert nodes[0]["type"] == "document"
        assert [nodes[j]["type"] for j in range(1, m + 1)] == ["sentence"] * m
        expected = {(0, j) for j in range(1, m + 1)} | {(j, j + 1) for j in range(1, m)}
        for node in nodes[m + 1:]:
            assert node["type"].startswith("amr_")
            expected.add((node["sentence_index"] + 1, node["index"]))
        for edge in mapping["amr_edges"]:
            u, v = edge["source"], edge["target"]
            assert nodes[u]["sentence_index"] == nodes[v]["sentence_index"] == edge["sentence_index"]
            expected.add((min(u, v), max(u, v)))
        row, col = adjacency.nonzero()
        assert expected == {(int(u), int(v)) for u, v in zip(row, col) if u <= v}
        source_path = SOURCE / f"{doc}.json"
        assert digest(source_path) == input_records[doc]["source_json_sha256"]
        article = read(source_path)["clean_article"]
        assert len(article) == m
        for node, source in zip(nodes, sources):
            index = node["index"]
            assert source["node_index"] == index and source["node_id"] == node["id"]
            assert source["source_node_index"] == node["source_node_index"]
            kind = source["feature_source"]
            if node["type"] in {"document", "sentence"}:
                assert kind == "virtual_zero" and np.all(features[index] == 0)
            else:
                assert np.linalg.norm(features[index]) > 0
                if kind == "processed_node_label":
                    label = source["processed_label"]
                    np.testing.assert_array_equal(features[index], label_vectors[label])
                    used.add(label)
                else:
                    assert kind == "sentence_context"
                    indices = source["word_indices"]
                    assert indices and indices == sorted(set(indices))
                    assert source["sentence_index"] == node["sentence_index"]
                    assert source["aligned_words"] == [article[node["sentence_index"]][j] for j in indices]
            totals[kind] += 1
        assert record["removed_wiki_nodes"] == len(mapping["removed_source_node_indices"])
        totals.update(documents=1, sentences=m, nodes=n, directed_edges=adjacency.nnz,
                      removed_wiki_nodes=record["removed_wiki_nodes"])
    assert dict(totals) == report["totals"] and used == set(label_vectors)
    for suffix in (".adjacency.npz", ".features.npy", ".nodes.json", ".feature_sources.json"):
        assert len(list((OUT / "train").glob(f"*{suffix}"))) == 1000
    target = ROOT / "artifacts/E024/flag-pilot/feature-audit"
    original_audit = read(target / "report.json")
    assert original_audit["passed"] and original_audit["bundle_manifest_sha256"] == digest(OUT / "bundle_manifest.json")
    result = {"passed": True, "totals": dict(totals), "bundle_manifest_sha256": digest(OUT / "bundle_manifest.json"),
              "scope": "Retained bundle integrity, topology, feature routing and source-span checks; original full pre-cleanup audit retained separately"}
    (target / "integrity_report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
