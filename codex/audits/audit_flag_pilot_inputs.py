"""Read-only coverage audit of exact factuality top 1000 and local recovery sources."""
import csv
import json
import sqlite3
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/liputan6"


def main():
    with (DATA / "faktualitas_lip6_v2.csv").open(encoding="utf-8-sig", newline="") as stream:
        ranked = [r for r in csv.DictReader(stream) if r["split"] == "train"]
    ranked.sort(key=lambda r: (-float(r["prob_yes_factuality"]), int(r["id"])))
    parent = set(json.loads((ROOT / "datasets/locks/liputan6_train_116663/split_manifest.json").read_text())["train"])
    issues = []
    with sqlite3.connect((DATA / "amr_graphs/sqlite/train.sqlite").resolve().as_uri() + "?mode=ro", uri=True) as db:
        for rank, row in enumerate(ranked[:1000], 1):
            doc_id = row["id"]
            path = DATA / f"source/Liputan6/liputan6/liputan6_data/canonical/train/{doc_id}.json"
            n = len(json.loads(path.read_text(encoding="utf-8-sig"))["clean_article"]) if path.exists() else 0
            indices = [r[0] for r in db.execute("SELECT sent_idx FROM graphs WHERE split='train' AND doc_id=? ORDER BY sent_idx", (doc_id,))]
            if not n or indices != list(range(n)):
                issues.append({"doc_id": doc_id, "rank": rank, "canonical_sentences": n,
                               "sqlite_sentence_indices": indices, "in_full_lock": doc_id in parent})
    with zipfile.ZipFile(DATA / "amr_graphs/archives/train.zip") as archive:
        names = archive.namelist()
        for issue in issues:
            prefix = issue["doc_id"] + "_"
            issue["archive_files"] = [name for name in names if Path(name).name.startswith(prefix)]
    report = {"ranked_train_rows": len(ranked), "selected_documents": 1000,
              "outside_full_lock": sum(r["id"] not in parent for r in ranked[:1000]),
              "issues": issues}
    out = ROOT / "artifacts/flag_pilot_input_audit"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
