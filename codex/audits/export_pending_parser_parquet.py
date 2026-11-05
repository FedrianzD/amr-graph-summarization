"""Export only audited missing train sentences, preserving source Arrow schema."""
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from export_missing_parser_ids import OUT, sha256


def main():
    report = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    source = Path(report["source"])
    if sha256(source) != report["source_sha256"]:
        raise ValueError("Source changed since missing-ID audit")
    output = OUT / "analysis_data_pending.parquet"
    if output.exists():
        raise FileExistsError(output)
    ids = pd.read_csv(OUT / "missing_train_sentences.csv", dtype={"id": str})["id"].tolist()
    table = pq.read_table(source)
    pending = table.filter(pc.is_in(pc.cast(table["id"], pa.string()), value_set=pa.array(ids)))
    if pending.num_rows != len(ids) or pc.cast(pending["id"], pa.string()).to_pylist() != ids:
        raise ValueError("Pending rows do not match audited missing IDs in source order")
    if set(pc.cast(pending["split"], pa.string()).to_pylist()) != {"train"}:
        raise ValueError("Unexpected split")
    pq.write_table(pending, output, compression="zstd")
    restored = pq.read_table(output)
    if not pending.equals(restored, check_metadata=True):
        raise ValueError("Parquet round trip changed data or schema")
    result = dict(file=str(output), sentences=pending.num_rows,
                  documents=len(set(pc.cast(pending["doc_id"], pa.string()).to_pylist())),
                  columns=pending.column_names, sha256=sha256(output),
                  bytes=output.stat().st_size, source_schema_preserved=True,
                  database_snapshot_sha256=report["database_sha256"])
    (OUT / "pending_parquet_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
