"""Create or verify an immutable Liputan6 training cohort (default lock: 116,663 documents)."""
import argparse
import hashlib
import json
import sqlite3
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LOCK = ROOT / "datasets/locks/liputan6_train_116663"
DEFAULT_MANIFEST = ROOT / "datasets/bundles/liputan6_full_116663/split_manifest.json"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def ordered_hash(ids):
    return hashlib.sha256(json.dumps(ids, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def content_fingerprints(rows):
    return {field.replace("_sha256", "_ordered_sha256"): ordered_hash([r[field] for r in rows])
            for field in ("source_json_sha256", "amr_rows_sha256")}


def read_manifest(path):
    manifest = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    groups = [manifest[s] for s in ("train", "dev", "test")]
    if any(not isinstance(i, str) or not i or not i.isdigit() for group in groups for i in group):
        raise ValueError("Expected numeric document IDs stored as strings")
    sets = [set(group) for group in groups]
    if not groups[0] or any(len(g) != len(s) for g, s in zip(groups, sets)):
        raise ValueError("Empty train split or duplicate split IDs")
    if any(sets[i] & sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Train/dev/test overlap")
    return manifest


def input_rows(manifest, source, database):
    ids = manifest["train"]
    wanted = set(ids)
    summaries = {}
    # Stable per-document hash of all sentence rows, including the stored PENMAN text.
    with sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True) as db:
        current, h, count, invalid = None, None, 0, False
        for doc, idx, sid, text in db.execute(
            "SELECT doc_id,sent_idx,sentence_id,amr_penman FROM graphs "
            "WHERE split='train' ORDER BY doc_id,sent_idx"
        ):
            if doc not in wanted:
                continue
            if doc != current:
                if current is not None:
                    summaries[current] = (count, invalid, h.hexdigest())
                current, h, count, invalid = doc, hashlib.sha256(), 0, False
            invalid |= idx != count or sid != f"{doc}_{idx}" or not isinstance(text, str) or not text.strip()
            h.update(json.dumps([idx, sid, text], ensure_ascii=False, separators=(",", ":")).encode() + b"\n")
            count += 1
        if current is not None:
            summaries[current] = (count, invalid, h.hexdigest())
    print(f"Hashed AMR rows for {len(summaries):,} selected documents", flush=True)

    def one(item):
        order, doc = item
        raw = (Path(source) / "train" / f"{doc}.json").read_bytes()
        article = json.loads(raw.decode("utf-8-sig"))["clean_article"]
        n = len(article)
        actual = summaries.get(doc)
        if not isinstance(article, list) or not n or actual is None or actual[:2] != (n, False):
            raise ValueError(f"Canonical/AMR sentence coverage failed: {doc}")
        return dict(split="train", doc_id=doc, train_order=order, sentence_count=n,
                    source_json_sha256=hashlib.sha256(raw).hexdigest(), amr_rows_sha256=actual[2])

    rows = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        for row in pool.map(one, enumerate(ids)):
            rows.append(row)
            if len(rows) % 10000 == 0 or len(rows) == len(ids):
                print(f"Checked source/AMR alignment {len(rows):,}/{len(ids):,}", flush=True)
    return rows


def load_locked_train_ids(folder=DEFAULT_LOCK, manifest_path=None):
    """Fail closed on changed files, IDs, order, counts, or split membership."""
    folder = Path(folder)
    receipt = json.loads((folder / "lock.json").read_text())
    if receipt["schema_version"] != "liputan6-training-lock-json-v1":
        raise ValueError("Unsupported lock schema")
    for name, expected in receipt["files_sha256"].items():
        if name != "split_manifest.json" or digest(folder / name) != expected:
            raise ValueError(f"Lock checksum mismatch: {name}")
    if set(receipt["files_sha256"]) != {"split_manifest.json"}:
        raise ValueError("Incomplete lock receipt")
    frozen = read_manifest(folder / "split_manifest.json")
    ids = frozen["train"]
    if receipt["train_documents"] != len(ids):
        raise ValueError("Wrong document count in lock receipt")
    if ordered_hash(ids) != receipt["ordered_train_ids_sha256"]:
        raise ValueError("Locked IDs/order changed")
    if any(len(frozen[s]) != receipt[f"{s}_documents"] for s in ("dev", "test")):
        raise ValueError("Locked split counts changed")
    if manifest_path is not None:
        candidate = read_manifest(manifest_path)
        if any(candidate[s] != frozen[s] for s in ("train", "dev", "test")):
            raise ValueError("Training manifest differs from locked split membership/order")
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true", help="Create once; refuse to overwrite an existing lock")
    parser.add_argument("--lock-dir", type=Path, default=DEFAULT_LOCK)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--database", type=Path)
    parser.add_argument("--verify-inputs", action="store_true", help="Also rehash current canonical articles and AMR rows")
    args = parser.parse_args()
    manifest = read_manifest(args.manifest)
    if args.create or args.verify_inputs:
        config = {} if args.source_root and args.database else json.loads(
            (ROOT / "experiments/archive/E007/runs/s42/config/config.json").read_text())
        source = args.source_root or Path(config["source_root"])
        database = args.database or Path(config["train_amr_db"])
    if args.create:
        if args.lock_dir.exists():
            raise FileExistsError(f"Lock already exists; refusing replacement: {args.lock_dir}")
        rows = input_rows(manifest, source, database)
        args.lock_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".lock-", dir=args.lock_dir.parent) as temp:
            stage = Path(temp) / "dataset"
            stage.mkdir()
            (stage / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            receipt = dict(schema_version="liputan6-training-lock-json-v1", created_utc=datetime.now(timezone.utc).isoformat(),
                           train_documents=len(manifest["train"]), train_sentences=sum(r["sentence_count"] for r in rows),
                           dev_documents=len(manifest["dev"]), test_documents=len(manifest["test"]),
                           ordered_train_ids_sha256=ordered_hash(manifest["train"]),
                           origin_manifest_sha256=digest(args.manifest),
                           amr_hash_encoding="UTF-8 compact JSON [sent_idx,sentence_id,amr_penman] + LF, in sent_idx order",
                           scope="Locks selected IDs, order, canonical article bytes and AMR rows; does not lock features, adjacency, software, or GPU determinism.",
                           files_sha256={"split_manifest.json": digest(stage / "split_manifest.json")},
                           **content_fingerprints(rows))
            (stage / "lock.json").write_text(json.dumps(receipt, indent=2) + "\n")
            load_locked_train_ids(stage, args.manifest)
            stage.rename(args.lock_dir)
    ids = load_locked_train_ids(args.lock_dir, args.manifest)
    if args.verify_inputs:
        rows = input_rows(manifest, source, database)
        receipt = json.loads((args.lock_dir / "lock.json").read_text())
        if (any(receipt[k] != v for k, v in content_fingerprints(rows).items())
                or sum(r["sentence_count"] for r in rows) != receipt["train_sentences"]):
            raise ValueError("Canonical article or AMR contents changed since lock creation")
    print(f"VERIFIED: {len(ids):,} locked training documents; {args.lock_dir}", flush=True)


if __name__ == "__main__":
    main()
