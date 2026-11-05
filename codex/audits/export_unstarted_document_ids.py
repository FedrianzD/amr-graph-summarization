"""Export train documents absent from SQLite and the external completed-ID log."""
import hashlib
import json
import sqlite3
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/liputan6/processed/analysis_data_fixed.parquet"
DATABASE = ROOT / "data/liputan6/amr_graphs/sqlite/train.sqlite"
COMPLETED = ROOT / "data/liputan6/amr_graphs/parsed_article_ids.jsonl"
OUT = ROOT / "artifacts/data-preparation/unstarted-documents"


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    frame = pd.read_parquet(SOURCE, columns=["doc_id", "split"])
    ordered = frame.loc[frame.split.astype(str).eq("train"), "doc_id"].astype(str).drop_duplicates().tolist()
    expected = set(ordered)
    completed = set()
    with COMPLETED.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            if set(row) != {"id"} or not isinstance(row["id"], str) or not row["id"].isdigit():
                raise ValueError(f"Invalid completed-ID row {number}")
            if row["id"] in completed:
                raise ValueError(f"Duplicate completed ID: {row['id']}")
            completed.add(row["id"])
    print(f"Loaded {len(expected):,} train IDs and {len(completed):,} completed-log IDs", flush=True)
    with sqlite3.connect(DATABASE.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        # A single read transaction gives a consistent snapshot without changing the DB.
        connection.execute("BEGIN")
        present = {str(row[0]) for row in connection.execute(
            "SELECT DISTINCT doc_id FROM graphs WHERE split='train'")}
        connection.rollback()
    result = [doc for doc in ordered if doc not in present and doc not in completed]
    assert len(result) == len(set(result))
    assert not set(result) & (present | completed)
    OUT.mkdir(parents=True)
    output = OUT / "unstarted_train_document_ids.jsonl"
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        for doc in result:
            stream.write(json.dumps({"id": doc}) + "\n")
    report = dict(source=str(SOURCE), database=str(DATABASE), completed_log=str(COMPLETED),
                  train_documents=len(expected), database_train_documents=len(present & expected),
                  absent_from_database=len(expected-present), completed_log_documents=len(completed),
                  completed_log_absent_from_database=len((completed & expected)-present),
                  completed_log_already_in_database=len(completed & present & expected),
                  completed_log_outside_train=sorted(completed-expected),
                  remaining_unstarted_documents=len(result), output=str(output),
                  output_sha256=fingerprint(output), source_sha256=fingerprint(SOURCE),
                  completed_log_sha256=fingerprint(COMPLETED),
                  policy="Exclude any train document with at least one SQLite row; external log IDs treated as completed per user instruction. No graph completeness or quality claim.")
    (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
