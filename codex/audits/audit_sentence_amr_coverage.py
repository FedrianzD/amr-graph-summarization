"""Read-only check of selected documents against canonical sentences and AMR rows."""
import json
import sqlite3
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/data-preparation/amr-coverage"


def main():
    started = time.monotonic()
    config = json.loads((ROOT / "runs/E007/s42/config.json").read_text())
    manifest_path = ROOT / "artifacts/E022/inputs/split_manifest.json"
    ids = json.loads(manifest_path.read_text())["train"]
    assert len(ids) == len(set(ids)), "Duplicate selected document IDs"
    OUT.mkdir(parents=True, exist_ok=True)
    database = Path(config["train_amr_db"])
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        stats = {row[0]: row[1:] for row in db.execute("""
            SELECT doc_id, COUNT(*), COUNT(DISTINCT sent_idx), MIN(sent_idx), MAX(sent_idx),
              SUM(CASE WHEN sentence_id = doc_id || '_' || sent_idx THEN 0 ELSE 1 END),
              SUM(CASE WHEN amr_penman IS NULL OR TRIM(amr_penman) = '' THEN 1 ELSE 0 END)
            FROM graphs WHERE split='train' GROUP BY doc_id
        """)}
    print(f"Indexed {len(stats):,} database documents; checking {len(ids):,} selected documents", flush=True)
    source = Path(config["source_root"]) / "train"

    def check(doc_id):
        try:
            document = json.loads((source / f"{doc_id}.json").read_text(encoding="utf-8-sig"))
            sentences = document["clean_article"]
            if not isinstance(sentences, list) or not sentences:
                return doc_id, 0, "invalid canonical sentence list", None
            n = len(sentences)
            actual = stats.get(doc_id)
            expected = (n, n, 0, n - 1, 0, 0)
            return doc_id, n, None if actual == expected else "AMR coverage mismatch", actual
        except Exception as exc:
            return doc_id, 0, f"{type(exc).__name__}: {exc}", None

    issues = []
    total_sentences = 0
    checked = 0
    with ThreadPoolExecutor(max_workers=16) as pool:
        for doc_id, n, issue, actual in pool.map(check, ids):
            checked += 1
            total_sentences += n
            if issue:
                issues.append(dict(doc_id=doc_id, canonical_sentences=n, issue=issue,
                                   database_stats=actual))
            if checked % 10000 == 0 or checked == len(ids):
                progress = dict(checked_documents=checked, selected_documents=len(ids),
                                canonical_sentences=total_sentences, issues=issues,
                                elapsed_seconds=round(time.monotonic() - started, 1))
                (OUT / "progress.json").write_text(json.dumps(progress, indent=2))
                print(f"Checked {checked:,}/{len(ids):,}; issues={len(issues)}", flush=True)
    report = dict(manifest=str(manifest_path), database=str(database), source=str(source),
                  selected_documents=len(ids), checked_documents=checked,
                  passed_documents=checked-len(issues), canonical_sentences=total_sentences,
                  issue_count=len(issues), issue_types=dict(Counter(x["issue"] for x in issues)),
                  issues=issues, elapsed_seconds=round(time.monotonic()-started, 1),
                  checks=["Original canonical clean_article sentence count", "Exactly N AMR rows",
                          "N distinct sentence indices, minimum 0, maximum N-1",
                          "Every sentence_id equals doc_id + '_' + sent_idx", "Nonempty AMR text"],
                  limitations="Checks sentence coverage and stored text presence; does not parse graphs or verify semantics.")
    (OUT / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("checked_documents", "passed_documents", "canonical_sentences", "issue_count", "elapsed_seconds")}), flush=True)


if __name__ == "__main__":
    main()
