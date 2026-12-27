"""Write a self-contained bundle folder (train, dev, test) for one locked cohort.

The folder holds everything the E061 and IndoT5 notebooks read:

  split_manifest.json, lock.json   the cohort (copied from the lock)
  {split}_NN.pt                    one record per document: id, embeddings (SBERT, n x 768),
                                   adjacency (SMATCH, n x n), sentences, reference, gold, oracle_signature
  articles/{split}.jsonl           canonical articles in manifest order (IndoT5 reads these)
  checksums.json                   size and SHA-256 of every file

Records are copied from the source bundle, never recomputed. Files that are
unchanged (dev/test, or everything for the full cohort) are hard links, so a
new bundle only costs the space of its filtered train files.

Usage:
  conda run --name amr-graph-summarization python scripts/data/make_drive_bundle.py \
      --lock-dir datasets/locks/liputan6_train_51290 --name liputan6_noabsent_51290
"""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import torch

from lock_training_dataset import load_locked_train_ids

SHARD_DOCS = 5000


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.link(src, dst)


def write_train_shards(src_bundle, ids, out):
    """Copy the selected train records into new shards, in manifest order."""
    wanted = set(ids)
    records = {}
    for path in sorted(src_bundle.glob("train_*.pt")):
        print(f"reading {path.name}", flush=True)
        for row in torch.load(path, map_location="cpu", weights_only=True):
            if row["id"] in wanted:
                records[row["id"]] = row
    missing = wanted - records.keys()
    if missing:
        raise SystemExit(f"{len(missing)} train documents missing from {src_bundle}, e.g. {sorted(missing)[:5]}")
    for i in range(0, len(ids), SHARD_DOCS):
        torch.save([records[d] for d in ids[i:i + SHARD_DOCS]], out / f"train_{i // SHARD_DOCS + 1:02d}.pt")


def write_train_articles(src, ids, dst):
    wanted = set(ids)
    order = []
    with open(src, encoding="utf-8") as f, open(dst, "w", encoding="utf-8", newline="\n") as g:
        for line in f:
            doc_id = json.loads(line)["id"]
            if doc_id in wanted:
                g.write(line)
                order.append(doc_id)
    if order != ids:
        raise SystemExit("train articles are not in the lock's order")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lock-dir", type=Path, required=True)
    ap.add_argument("--name", required=True, help="see datasets/README.md for the naming convention")
    ap.add_argument("--source-bundle", type=Path, default=Path("datasets/bundles/liputan6_full_193702"))
    ap.add_argument("--articles", type=Path, default=Path("data/liputan6/articles"))
    ap.add_argument("--out-root", type=Path, default=Path("datasets/drive_upload"))
    args = ap.parse_args()

    ids = load_locked_train_ids(args.lock_dir, args.lock_dir / "split_manifest.json")
    manifest = json.loads((args.lock_dir / "split_manifest.json").read_text("utf-8"))
    source = json.loads((args.source_bundle / "split_manifest.json").read_text("utf-8"))
    if manifest["dev"] != source["dev"] or manifest["test"] != source["test"]:
        raise SystemExit("dev/test differ from the source bundle")
    if not set(ids) <= set(source["train"]):
        raise SystemExit("train IDs are not a subset of the source bundle")
    full = ids == source["train"]

    out = args.out_root / args.name
    if out.exists():
        raise SystemExit(f"{out} exists; remove it first")
    stage = out.with_name(out.name + ".partial")
    shutil.rmtree(stage, ignore_errors=True)
    (stage / "articles").mkdir(parents=True)

    for name in ("split_manifest.json", "lock.json"):
        shutil.copyfile(args.lock_dir / name, stage / name)
    for split in ("dev", "test") + (("train",) if full else ()):
        for path in sorted(args.source_bundle.glob(f"{split}_*.pt")):
            link(path, stage / path.name)
        link(args.articles / f"{split}.jsonl", stage / "articles" / f"{split}.jsonl")
    if not full:
        write_train_shards(args.source_bundle, ids, stage)
        write_train_articles(args.articles / "train.jsonl", ids, stage / "articles" / "train.jsonl")

    files = {}
    for path in sorted(p for p in stage.rglob("*") if p.is_file()):
        rel = path.relative_to(stage).as_posix()
        files[rel] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
        print(f"hashed {rel}", flush=True)
    counts = {s: len(manifest[s]) for s in ("train", "dev", "test")}
    report = {
        "bundle": args.name,
        "documents": counts,
        "selection": manifest.get("selection", ""),
        "source_bundle": args.source_bundle.name,
        "lock": args.lock_dir.name,
        "files": files,
    }
    (stage / "checksums.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    stage.rename(out)
    print(f"wrote {out}: {counts}")


if __name__ == "__main__":
    main()
