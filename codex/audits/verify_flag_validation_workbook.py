"""Independently rescore predictions and inspect the saved XLSX XML."""
import hashlib
import json
from pathlib import Path
import statistics
import xml.etree.ElementTree as ET
import zipfile

from rouge_score import rouge_scorer

ROOT = Path(__file__).resolve().parents[2]
JSON = ROOT / "artifacts/E024/flag-pilot/dev1000-predictions/predictions.json"
XLSX = ROOT / "outputs/01a14809-7bc8-7fd1-8d26-c59210e97f7d/validasi_1000_SRG_vs_AMR.xlsx"
NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def main():
    report = json.loads(JSON.read_text(encoding="utf-8"))
    rows = report["rows"]
    full = json.loads((ROOT / "datasets/locks/liputan6_train_116663/split_manifest.json").read_text())
    assert [r["id"] for r in rows] == full["dev"][:1000]
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    for i, row in enumerate(rows):
        assert row["validation_group"] == ("Pemilihan checkpoint" if i < 500 else "Validasi tambahan")
        for arm in ("original", "hybrid"):
            result = row[arm]
            selected = result["selected_sentences"]
            assert selected == sorted(set(selected)) and 1 <= len(selected) <= 2
            assert result["summary"] == " ".join(row["sentences"][j] for j in selected)
            for name, score in scorer.score(row["reference"], result["summary"]).items():
                assert abs(result[name + "_f1"] - score.fmeasure) < 1e-12
    with zipfile.ZipFile(XLSX) as archive:
        names = archive.namelist()
        shared = []
        if "xl/sharedStrings.xml" in names:
            shared = ["".join(t.itertext()) for t in ET.fromstring(archive.read("xl/sharedStrings.xml")).findall("s:si", NS)]
        def read_sheet(index):
            tree = ET.fromstring(archive.read(f"xl/worksheets/sheet{index}.xml"))
            cells = {}
            for c in tree.findall("s:sheetData/s:row/s:c", NS):
                value = c.find("s:v", NS)
                if c.get("t") == "s":
                    value = shared[int(value.text)]
                elif c.get("t") == "inlineStr":
                    value = "".join(c.find("s:is", NS).itertext())
                elif value is not None:
                    value = value.text if c.get("t") == "str" else float(value.text)
                else:
                    value = ""
                assert c.get("t") != "e", (index, c.get("r"), value)
                cells[c.get("r")] = (value, c.find("s:f", NS))
            return tree, cells
        summary_tree, summary = read_sheet(1)
        prediction_tree, predictions = read_sheet(2)
        source_tree, source = read_sheet(3)
        for i, row in enumerate(rows, 7):
            assert str(predictions[f"A{i}"][0]) == row["id"]
            assert predictions[f"B{i}"][0] == row["validation_group"]
            assert predictions[f"C{i}"][0] == row["reference"]
            assert predictions[f"D{i}"][0] == row["original"]["summary"]
            assert predictions[f"H{i}"][0] == row["hybrid"]["summary"]
            for arm, columns in (("original", "EFG"), ("hybrid", "IJK")):
                for col, key in zip(columns, ("rouge1_f1", "rouge2_f1", "rougeL_f1")):
                    assert abs(predictions[f"{col}{i}"][0] - row[arm][key]*100) < 1e-8
            for col, key in zip("LMN", ("rouge1_f1", "rouge2_f1", "rougeL_f1")):
                value, formula = predictions[f"{col}{i}"]
                assert formula is not None
                assert abs(value - (row["hybrid"][key] - row["original"][key])*100) < 1e-8
            for arm, col in (("original", "O"), ("hybrid", "P")):
                assert predictions[f"{col}{i}"][0] == ", ".join(str(j+1) for j in row[arm]["selected_sentences"])
            assert predictions[f"Q{i}"][0] == "Belum ditinjau" and predictions[f"S{i}"][0] == "Belum ditinjau"
        for group, subset, start in (("Semua", rows, 7), ("Pemilihan checkpoint", rows[:500], 10), ("Validasi tambahan", rows[500:], 13)):
            for arm, offset in (("original", 0), ("hybrid", 1)):
                for col, key in zip("DEF", ("rouge1_f1", "rouge2_f1", "rougeL_f1")):
                    value, formula = summary[f"{col}{start+offset}"]
                    assert formula is not None and abs(value - statistics.mean(r[arm][key]*100 for r in subset)) < 1e-8
                assert summary[f"B{start+offset}"][0] == len(subset)
        source_index = 7
        for row in rows:
            for j, sentence in enumerate(row["sentences"], 1):
                assert source[f"A{source_index}"][0] == row["id"]
                assert source[f"B{source_index}"][0] == j
                assert source[f"C{source_index}"][0] == sentence
                source_index += 1
        for tree in (prediction_tree, source_tree):
            pane = tree.find("s:sheetViews/s:sheetView/s:pane", NS)
            assert pane is not None and pane.get("xSplit") == "2" and pane.get("ySplit") == "6", ET.tostring(pane)
        assert len(prediction_tree.findall("s:dataValidations/s:dataValidation", NS)) == 2
        tables = [n for n in names if n.startswith("xl/tables/table") and n.endswith(".xml")]
        assert len(tables) == 2
        assert any(ET.fromstring(archive.read(t)).get("ref") == "A6:T1006" for t in tables)
    result = {"status": "passed", "documents": 1000, "prediction_scores_independently_rescored": 2000,
              "source_sentences": source_index-7, "cohort_order_verified": True,
              "xlsx_values_and_formula_caches_verified": True, "panes_filters_validation_verified": True,
              "xlsx_sha256": hashlib.sha256(XLSX.read_bytes()).hexdigest()}
    (ROOT / "artifacts/E024/flag-pilot/workbook/audit_report.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
