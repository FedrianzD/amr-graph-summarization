"""Make a train split without documents whose AMR graphs name absent entities.

An entity is "absent" when no token of its AMR name appears in the source
sentence (see ne_grounding_audit.py). A document is dropped when the share of
its sentences with an absent entity is above --max-share; --max-share 0 drops
every document with at least one. Dev and test are copied unchanged, and the
kept train IDs stay in the original lock order.

Usage:
  conda run --name amr-graph-summarization python scripts/data/filter_absent_entities.py \
      --max-share 0 --out tmp/noabsent_manifest.json
Then lock the result with lock_training_dataset.py --create.
"""
import argparse
import json
import sqlite3
from collections import Counter
from pathlib import Path

from ne_grounding_audit import SNT_RE, classify, names_in, norm


def absent_counts(db_path):
    """Per document: (sentences, sentences with an absent entity)."""
    sentences, absent = Counter(), Counter()
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    for doc_id, graph in con.execute("SELECT doc_id, amr_penman FROM graphs WHERE split = 'train'"):
        sentences[doc_id] += 1
        m = SNT_RE.search(graph)
        sent = norm(m.group(1) if m else "")
        if any(classify(name, sent) == "absent" for name, _ in names_in(graph)):
            absent[doc_id] += 1
    return sentences, absent


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--max-share", type=float, required=True, help="0 = drop any document with an absent entity")
    ap.add_argument("--manifest", default="datasets/locks/liputan6_train_193702/split_manifest.json")
    ap.add_argument("--db", default="data/liputan6/amr_graphs/sqlite/train.sqlite")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text("utf-8"))
    sentences, absent = absent_counts(args.db)
    missing = [d for d in manifest["train"] if sentences[d] == 0]
    if missing:
        raise SystemExit(f"{len(missing)} locked train documents have no AMR rows, e.g. {missing[:5]}")

    keep = [d for d in manifest["train"] if absent[d] / sentences[d] <= args.max_share]
    rule = ("no sentence with an absent AMR entity" if args.max_share == 0
            else f"at most {args.max_share:.0%} of sentences with an absent AMR entity")
    out = {
        "train": keep,
        "dev": manifest["dev"],
        "test": manifest["test"],
        "selection": f"train documents of {args.manifest} with {rule} (scripts/data/filter_absent_entities.py); "
                     "original order kept; dev/test unchanged",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", "utf-8")
    dropped = len(manifest["train"]) - len(keep)
    print(f"kept {len(keep):,} of {len(manifest['train']):,} train documents (dropped {dropped:,}) -> {args.out}")


if __name__ == "__main__":
    main()
