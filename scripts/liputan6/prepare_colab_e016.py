"""Package frozen E007 inputs for position-only E016 training on Colab."""
import hashlib
import json
import shutil
import sqlite3
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/E016/inputs"
PARENT = ROOT / "runs/E007/s42"
DATA = ROOT / "data/liputan6"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    config = json.loads((PARENT / "config.json").read_text())
    manifest = json.loads((PARENT / "split_manifest.json").read_text())
    assert hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest() == config["split_manifest_sha256"]
    assert len(manifest["train"]) == 50000 and len(manifest["dev"]) == 10972
    assert digest(DATA / "faktualitas_lip6_v2.csv") == config["factuality_csv_sha256"]
    assert config["oracle"]["max_sentences"] == 2
    source = Path(config["source_root"])
    notebook = ROOT / "notebooks/liputan6/local/train_gcn.ipynb"
    shutil.copy2(notebook, OUT / "train_gcn.source.ipynb")
    shutil.copy2(PARENT / "config.json", OUT / "parent_config.json")
    shutil.copy2(PARENT / "split_manifest.json", OUT / "split_manifest.json")
    shutil.copy2(PARENT / "selected_train_factuality.csv", OUT / "selected_train_factuality.csv")
    shutil.copy2(Path(__file__).with_name("train_colab_e016.py"), OUT / "train_colab_e016.py")
    # Validate exact AMR indices and IDs before transferring only the derived matrices.
    with sqlite3.connect(f"file:{Path(config['train_amr_db']).as_posix()}?mode=ro", uri=True) as db:
        stats = {str(row[0]): row[1:] for row in db.execute("""
            SELECT doc_id, COUNT(*), COUNT(DISTINCT sent_idx), MIN(sent_idx), MAX(sent_idx),
              SUM(CASE WHEN sentence_id = doc_id || '_' || sent_idx THEN 0 ELSE 1 END)
            FROM graphs WHERE split='train' GROUP BY doc_id
        """)}
    parts = []
    totals = {"positive": 0, "negative": 0}
    for split in ("train", "dev"):
        wanted = set(manifest[split])
        paths = [Path(p) for p in config["features"][split]]
        seen, buffer, part_number = set(), [], 0
        with np.load(DATA / f"adjacency_matrices/{split}.npz", allow_pickle=False) as matrices:
            for path in paths:
                print(f"Reading {path.name}", flush=True)
                records = torch.load(path, map_location="cpu", weights_only=True)
                for row in records:
                    doc_id = str(row["id"])
                    if doc_id not in wanted:
                        continue
                    if doc_id in seen:
                        raise ValueError(f"Duplicate {split}/{doc_id}")
                    seen.add(doc_id)
                    raw = row["embeddings"].float().contiguous().clone()
                    doc = json.loads((source / split / f"{doc_id}.json").read_text(encoding="utf-8-sig"))
                    sentences = [" ".join(tokens) for tokens in doc["clean_article"]]
                    reference = " ".join(" ".join(tokens) for tokens in doc["clean_summary"])
                    n = len(sentences)
                    if split == "train" and stats.get(doc_id) != (n, n, 0, n - 1, 0):
                        raise ValueError(f"AMR coverage mismatch: {doc_id}")
                    a = matrices[doc_id]
                    assert raw.shape == (n, 768) and a.shape == (n, n)
                    assert torch.isfinite(raw).all() and np.isfinite(a).all()
                    assert (a >= 0).all() and np.allclose(a, a.T, atol=1e-5, rtol=0)
                    cache = json.loads((PARENT / "oracle_cache" / split / f"{doc_id}.json").read_text())
                    signature = hashlib.sha256(json.dumps(
                        {"sentences": sentences, "reference": reference, "settings": config["oracle"]},
                        ensure_ascii=False, sort_keys=True).encode()).hexdigest()
                    assert cache["signature"] == signature and cache["settings"] == config["oracle"]
                    gold = cache["indices"]
                    assert gold == sorted(set(gold)) and len(gold) <= 2
                    assert all(type(i) is int and 0 <= i < n for i in gold)
                    if split == "train":
                        totals["positive"] += len(gold)
                        totals["negative"] += n - len(gold)
                    buffer.append({"id": doc_id, "embeddings": raw,
                                   "adjacency": torch.from_numpy(a.astype(np.float32)),
                                   "sentences": sentences, "reference": reference, "gold": gold,
                                   "oracle_signature": signature})
                    if len(buffer) == 5000:
                        part_number += 1
                        target = OUT / f"{split}_{part_number:02d}.pt"
                        torch.save(buffer, target)
                        parts.append({"name": target.name, "split": split, "documents": len(buffer)})
                        buffer = []
                        print(f"Saved {target.name}: {target.stat().st_size / 1e6:.1f} MB", flush=True)
                del records
            if buffer:
                part_number += 1
                target = OUT / f"{split}_{part_number:02d}.pt"
                torch.save(buffer, target)
                parts.append({"name": target.name, "split": split, "documents": len(buffer)})
            assert seen == wanted, (split, len(wanted - seen))
    assert totals == {"positive": 93579, "negative": 502943}, totals
    for part in parts:
        path = OUT / part["name"]
        part.update(bytes=path.stat().st_size, sha256=digest(path))
    files = {p.name: {"bytes": p.stat().st_size, "sha256": digest(p)}
             for p in OUT.iterdir() if p.suffix in {".py", ".json", ".ipynb", ".csv"}
             and p.name != "bundle_manifest.json"}
    report = {"experiment": "E016", "parent": "E007", "parts": parts, "files": files,
              "split_manifest_sha256": config["split_manifest_sha256"],
              "train_labels": totals, "test_evaluation": False,
              "amr_coverage_verified": True, "checkpoint_policy": "best.pt only",
              "note": "Train/dev only. Test IDs retained; test inputs are not required or evaluated."}
    (OUT / "bundle_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"parts": len(parts), "bytes": sum(p['bytes'] for p in parts),
                      "train_labels": totals}), flush=True)


if __name__ == "__main__":
    main()
