"""Independently verify all saved source-word BERT arrays and their provenance."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/liputan6/flag_experimental_bert_word_features_top1000_factuality"
SOURCE = ROOT / "data/liputan6/source/Liputan6/liputan6/liputan6_data/canonical"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    report = read(OUT / "word_feature_report.json")
    manifest = read(OUT / "split_manifest.json")
    assert digest(OUT / "split_manifest.json") == report["manifest_sha256"]
    assert len(report["documents"]) == len(set(manifest["train"])) == 1000
    assert [r["doc_id"] for r in report["documents"]] == manifest["train"]
    assert len(list((OUT / "train").glob("*.npz"))) == 1000
    assert len(list((OUT / "train").glob("*.words.json"))) == 1000
    totals = Counter()
    for record in report["documents"]:
        doc = record["doc_id"]
        path = OUT / "train" / f"{doc}.npz"
        word_path = OUT / "train" / f"{doc}.words.json"
        source_path = SOURCE / "train" / f"{doc}.json"
        assert digest(path) == record["sha256"]
        assert digest(word_path) == record["word_map_sha256"]
        assert digest(source_path) == record["source_json_sha256"]
        words = read(word_path)["words"]
        assert words == read(source_path)["clean_article"]
        with np.load(path, allow_pickle=False) as saved:
            assert saved.files == [f"sentence_{j:06d}" for j in range(len(words))]
            for j, sentence in enumerate(words):
                values = saved[f"sentence_{j:06d}"]
                assert values.shape == (len(sentence), 768)
                assert values.dtype == np.float32 and np.isfinite(values).all()
                assert np.all(np.linalg.norm(values, axis=1) > 0)
        totals.update(documents=1, sentences=len(words), words=sum(map(len, words)))
    assert all(totals[k] == report["totals"][k] for k in totals)
    result = {"passed": True, "totals": dict(totals), "manifest_sha256": report["manifest_sha256"],
              "model_revision": report["model"]["revision"],
              "scope": "Verified contextual source-word features; no graph-node matrices asserted"}
    target = ROOT / "artifacts/flag_bert_word_feature_audit"
    target.mkdir(parents=True, exist_ok=True)
    (target / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
