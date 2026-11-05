"""Compare exported train source IDs to the exported SQLite snapshot, read-only."""
import hashlib
import json
import sqlite3
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "artifacts/data-preparation/server-resume"
OUT = ROOT / "artifacts/data-preparation/amr-missing-ids"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    source = BUNDLE / "data/analysis_data_fixed.parquet"
    database = BUNDLE / "previous/train.sqlite"
    if OUT.exists():
        raise FileExistsError(OUT)
    frame = pd.read_parquet(source, columns=["id", "doc_id", "sent_idx", "split"])
    for column in ("id", "doc_id", "split"):
        frame[column] = frame[column].astype(str)
    frame = frame.loc[frame.split.eq("train")].copy()
    if frame.duplicated("id").any() or not frame.id.eq(frame.doc_id + "_" + frame.sent_idx.astype(int).astype(str)).all():
        raise ValueError("Invalid or duplicate source IDs")
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError("SQLite integrity check failed")
        bad = db.execute("""SELECT COUNT(*) FROM graphs WHERE split='train' AND
            (sentence_id != doc_id || '_' || sent_idx OR amr_penman IS NULL
             OR length(trim(amr_penman))=0)""").fetchone()[0]
        if bad:
            raise ValueError(f"Invalid SQLite rows: {bad}")
        stored = {row[0] for row in db.execute("SELECT sentence_id FROM graphs WHERE split='train'")}
    missing = frame.loc[~frame.id.isin(stored)]
    frame["missing"] = ~frame.id.isin(stored)
    documents = frame.groupby("doc_id", sort=False).agg(
        total_sentences=("id", "size"), missing_sentences=("missing", "sum"))
    documents["parsed_sentences"] = documents.total_sentences - documents.missing_sentences
    documents["status"] = "partial"
    documents.loc[documents.parsed_sentences.eq(0), "status"] = "not_started"
    pending = documents.loc[documents.missing_sentences.gt(0)]
    OUT.mkdir(parents=True)
    missing.to_csv(OUT / "missing_train_sentences.csv", index=False)
    pending.to_csv(OUT / "missing_train_documents.csv")
    (OUT / "missing_train_sentence_ids.txt").write_text("".join(value + "\n" for value in missing.id), encoding="utf-8")
    (OUT / "missing_train_document_ids.txt").write_text("".join(value + "\n" for value in pending.index), encoding="utf-8")
    report = dict(split="train", source=str(source), database=str(database),
                  source_sha256=sha256(source), database_sha256=sha256(database),
                  source_documents=len(documents), source_sentences=len(frame),
                  parsed_source_sentences=len(frame)-len(missing), missing_sentences=len(missing),
                  complete_documents=len(documents)-len(pending), pending_documents=len(pending),
                  not_started_documents=int(pending.status.eq("not_started").sum()),
                  partial_documents=int(pending.status.eq("partial").sum()),
                  stored_ids_outside_source=len(stored-set(frame.id)),
                  limitation="Missing means no stored sentence ID; existing AMR semantic quality is not evaluated.")
    (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
