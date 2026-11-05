"""Independently verify every no-wiki graph and hybrid BERT feature row."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/liputan6"
OUT = DATA / "flag_experimental_no_wiki_hybrid_bert_top1000_factuality"
PARENT = DATA / "flag_experimental_adjacency_top1000_factuality"
WORDS = DATA / "flag_experimental_bert_word_features_top1000_factuality"
ALIGNED = DATA / "flag_experimental_bert_alignments_top1000_factuality_refined_v1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    report = read(OUT / "bundle_manifest.json")
    manifest = read(OUT / "split_manifest.json")
    assert manifest == read(PARENT / "split_manifest.json")
    assert len(manifest["train"]) == len(set(manifest["train"])) == 1000
    assert read(OUT / "cohort_lock.json") == read(PARENT / "lock.json")
    assert digest(OUT / "cohort_lock.json") == report["consumed_lock_sha256"]
    assert digest(OUT / "split_manifest.json") == report["consumed_manifest_sha256"]
    assert [r["doc_id"] for r in report["documents"]] == manifest["train"]
    assert report["model"] == read(WORDS / "word_feature_report.json")["model"]
    assert report["source_graph_report_sha256"] == digest(PARENT / "build_report.json")
    assert report["source_alignment_report_sha256"] == digest(ALIGNED / "alignment_report.json")
    assert report["source_word_feature_report_sha256"] == digest(WORDS / "word_feature_report.json")
    for filename, expected in report["files_sha256"].items():
        assert digest(OUT / filename) == expected
    with np.load(OUT / "fallback_label_embeddings.npz", allow_pickle=False) as cache:
        labels, values = cache["labels"], cache["embeddings"]
    assert values.shape == (len(labels), 768) and values.dtype == np.float32
    assert np.isfinite(values).all() and len(set(labels)) == len(labels)
    label_vectors = dict(zip(labels, values))
    totals, used_labels = Counter(), set()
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
        original = read(PARENT / "train" / f"{doc}.nodes.json")
        alignments = {r["node_index"]: r for r in read(ALIGNED / "train" / f"{doc}.alignments.json")["alignments"]}
        keep = [n["index"] for n in original["nodes"] if not (n["type"] == "amr_literal" and n.get("role") == ":wiki")]
        assert [n["source_node_index"] for n in mapping["nodes"]] == keep
        assert len(features) == len(sources) == len(keep) == record["nodes"]
        assert features.shape == (len(keep), 768) and features.dtype == np.float32
        assert adjacency.shape == (len(keep), len(keep)) and adjacency.dtype == np.uint8
        assert np.isfinite(features).all() and np.all(adjacency.data == 1)
        assert (adjacency != adjacency.T).nnz == 0
        assert sparse.csgraph.connected_components(adjacency, directed=False, return_labels=False) == 1
        assert not any(e["role"] == ":wiki" for e in mapping["amr_edges"])
        assert not any(n.get("role") == ":wiki" for n in mapping["nodes"])
        # Reconstruct the expected edge set independently from the source graph.
        remap = {old: new for new, old in enumerate(keep)}
        expected = set()
        m = original["sentence_count"]
        for j in range(m):
            expected.add((0, j + 1))
            if j:
                expected.add((j, j + 1))
        for old in keep:
            node = original["nodes"][old]
            if node["type"].startswith("amr_"):
                expected.add((node["sentence_index"] + 1, remap[old]))
        for edge in original["amr_edges"]:
            if edge["role"] != ":wiki":
                u, v = remap[edge["source"]], remap[edge["target"]]
                expected.add((min(u, v), max(u, v)))
        row, col = adjacency.nonzero()
        assert expected == {(int(u), int(v)) for u, v in zip(row, col) if u <= v}
        with np.load(WORDS / "train" / f"{doc}.npz", allow_pickle=False) as word_vectors:
            for index, (node, source) in enumerate(zip(mapping["nodes"], sources)):
                old = keep[index]
                assert node["index"] == source["node_index"] == index
                assert node["id"] == source["node_id"] == original["nodes"][old]["id"]
                assert source["source_node_index"] == old
                kind = source["feature_source"]
                if node["type"] in {"document", "sentence"}:
                    assert kind == "virtual_zero" and np.all(features[index] == 0)
                else:
                    assert np.linalg.norm(features[index]) > 0
                    alignment = alignments[old]
                    if alignment["status"] == "unresolved":
                        assert kind == "processed_node_label"
                        label = source["processed_label"]
                        assert label in label_vectors
                        np.testing.assert_array_equal(features[index], label_vectors[label])
                        used_labels.add(label)
                    else:
                        assert kind == "sentence_context"
                        assert source["word_indices"] == alignment["word_indices"]
                        vectors = word_vectors[f"sentence_{node['sentence_index']:06d}"]
                        np.testing.assert_array_equal(features[index], vectors[alignment["word_indices"]].mean(axis=0))
                totals[kind] += 1
        totals.update(documents=1, sentences=m, nodes=len(keep), directed_edges=adjacency.nnz,
                      removed_wiki_nodes=len(original["nodes"]) - len(keep))
    assert dict(totals) == report["totals"]
    assert used_labels == set(label_vectors)
    for suffix in (".adjacency.npz", ".features.npy", ".nodes.json", ".feature_sources.json"):
        assert len(list((OUT / "train").glob(f"*{suffix}"))) == 1000
    result = {"passed": True, "documents": 1000, "totals": dict(totals),
              "unique_fallback_labels": len(used_labels), "bundle_manifest_sha256": digest(OUT / "bundle_manifest.json")}
    target = ROOT / "artifacts/E024/flag-pilot/feature-audit"
    target.mkdir(parents=True, exist_ok=True)
    (target / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
