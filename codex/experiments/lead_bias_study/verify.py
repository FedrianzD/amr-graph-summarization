"""Independent completion/integrity checks for the LEAD pilot artifacts."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import shutil

import numpy as np

import core as c
import study


def verify(final=False):
    protocol = c.read(c.OUT / "protocol.json")
    c.require(protocol["sources"] == study.source_files(), "Frozen source mismatch")
    for relative, expected in protocol["sources"].items():
        c.verify_file(c.OUT / "source" / relative, expected)
    for file, key in (("prepared.pt", "prepared_sha256"), ("study_manifest.json", "manifest_sha256"),
                      ("sentence_labels.json", "labels_sha256"), ("qualitative_ids.json", "sample_sha256"),
                      ("reference_only_packets.json", "reference_packets_sha256")):
        c.verify_file(c.OUT / file, protocol[key])
    manifest = c.read(c.OUT / "study_manifest.json")
    c.require(len(manifest["train"]) == len(manifest["dev"]) == 1000, "Cohort size changed")
    c.require(not set(manifest["train"]) & set(manifest["dev"]), "Train/dev overlap")
    labels = c.read(c.OUT / "sentence_labels.json")
    c.require([r["id"] for r in labels["train"]] == manifest["train"] and [r["id"] for r in labels["dev"]] == manifest["dev"], "Label order mismatch")
    c.require(sum(len(r["gold"]) == 1 for r in labels["dev"]) == 171, "Historical singleton count changed")
    sample = c.read(c.OUT / "qualitative_ids.json")
    c.require(len(sample["ids"]) == len(set(sample["ids"])) == 30 and all(doc in manifest["dev"][500:] for doc in sample["ids"]), "Invalid review sample")
    reference_notes = c.read(c.OUT / "reference_first_notes.json")
    c.require([r["id"] for r in reference_notes["notes"]] == sample["ids"], "Reference-first notes missing/misordered")
    rows = c.read(c.OUT / "training_summary.json")
    c.require(len(rows) == 30, "Not all30 training runs completed")
    orders = {}
    total_predictions = 0
    original = c.read(c.previous.SOURCE)["rows"]
    for seed in c.SEEDS:
        for variant in c.VARIANTS:
            initial_states = []
            for arm in c.ARMS:
                path = study.run_path(seed, variant, arm)
                summary = c.read(path / "summary.json")
                config = c.read(path / "config.json")
                c.require(summary["status"] == "completed" and summary["protocol_sha256"] == c.sha256(c.OUT / "protocol.json"), "Training run protocol mismatch")
                c.verify_file(path / "best.pt", summary["checkpoint_sha256"])
                c.verify_file(path / "best_logits.json", summary["logits_sha256"])
                c.verify_file(path / "study_manifest.json", protocol["manifest_sha256"])
                history = c.read(path / "history.json")
                c.require([r["epoch"] for r in history] == list(range(1, 11)), "Incomplete epoch history")
                c.require(all(math.isfinite(r["sentence_bce"]) and math.isfinite(r["dev_tuning_rouge1_f1"]) for r in history), "Nonfinite history")
                best = max(range(10), key=lambda i: history[i]["dev_tuning_rouge1_f1"])
                c.require(summary["best_epoch"] == best + 1 and summary["best_tuning_rouge1_f1"] == history[best]["dev_tuning_rouge1_f1"], "Checkpoint selection mismatch")
                c.require(config["parameters"] == {"early": 534273, "none": 526081, "late": 528129, "drop30": 534273, "drop50": 534273}[variant], "Model parameter count drift")
                initial_states.append(summary["initial_state_sha256"])
                if seed in orders:
                    c.require(orders[seed] == summary["shuffle_hashes"], "Document shuffle differs across paired study runs")
                orders[seed] = summary["shuffle_hashes"]
                values = c.read(path / "best_logits.json")
                c.require(values["ids"] == manifest["dev"], "Saved logits ID mismatch")
                c.require(all(len(v) == len(row["sentences"]) and all(math.isfinite(x) for x in v) for v, row in zip(values["logits"], original)), "Invalid saved sentence logits")
                prefix = f"s{seed}_{variant}_{arm}"
                folder = c.OUT / "evaluation"
                receipt = c.read(folder / f"{prefix}.json")
                c.require(receipt["checkpoint_sha256"] == summary["checkpoint_sha256"] and receipt["logits_sha256"] == summary["logits_sha256"], "Evaluated checkpoint mismatch")
                c.verify_file(folder / f"{prefix}.npz", receipt["npz_sha256"])
                c.verify_file(folder / f"{prefix}.jsonl.gz", receipt["predictions_sha256"])
                metrics = np.load(folder / f"{prefix}.npz", allow_pickle=False)["metrics"]
                c.require(metrics.shape == (8, 1000, len(c.METRICS)) and np.isfinite(metrics[:, :, :16]).all(), "Invalid evaluation metrics")
                previous_indices = {}
                with gzip.open(folder / f"{prefix}.jsonl.gz", "rt", encoding="utf-8") as stream:
                    count = 0
                    for line in stream:
                        prediction = json.loads(line)
                        cell, ordinal = divmod(count, 1000)
                        row = original[ordinal]
                        c.require(prediction["id"] == row["id"] and prediction["cell"] == c.CELL_NAMES[cell], "Prediction order mismatch")
                        indices = prediction["selected"]
                        c.require(indices == sorted(set(indices)) and 1 <= len(indices) <= 2 and all(0 <= i < len(row["sentences"]) for i in indices), "Invalid decoder selection")
                        length, block, clean = c.CELLS[cell]
                        c.require(prediction["raw_summary"] == c.render(row["sentences"], indices), "Raw summary mismatch")
                        c.require(prediction["summary"] == c.render(row["sentences"], indices, clean), "Processed summary mismatch")
                        if cell in (0, 2):
                            previous_indices[cell, ordinal] = indices
                        elif cell in (1, 3):
                            c.require(indices == previous_indices[cell - 1, ordinal], "Top2 cleaner changed selected indices")
                        for metric, value in prediction["metrics"].items():
                            expected = metrics[cell, ordinal, c.METRICS.index(metric)]
                            c.require((value is None and np.isnan(expected)) or (value is not None and abs(value-expected) <= 1e-12), "Prediction/NPZ metric mismatch")
                        if ordinal in (0, 499, 500, 999):
                            check = c.SCORER.score(row["reference"], prediction["summary"])
                            c.require(all(abs(check[name].fmeasure-prediction["metrics"][name+"_f1"]) <= 1e-12 for name in c.ROUGE_NAMES), "Independent ROUGE mismatch")
                        count += 1
                c.require(count == 8000, "Missing decoder predictions")
                total_predictions += count
            c.require(initial_states[0] == initial_states[1], "M1/M2 initial states differ")
    with (c.OUT / "per_seed_metrics.csv").open(encoding="utf-8") as stream:
        c.require(len(list(csv.DictReader(stream))) == 480, "Missing per-seed metrics")
    with (c.OUT / "threshold_tuning.csv").open(encoding="utf-8") as stream:
        tuning = list(csv.DictReader(stream))
    c.require(len(tuning) == 12120, "Missing threshold grid entries")
    for seed in c.SEEDS:
        for variant in c.VARIANTS:
            for arm in c.ARMS:
                receipt = c.read(c.OUT / "evaluation" / f"s{seed}_{variant}_{arm}.json")
                for block in (True, False):
                    for clean in (False, True):
                        subset = [r for r in tuning if int(r["seed"]) == seed and r["variant"] == variant and r["arm"] == arm
                                  and r["block"] == str(block) and r["clean"] == str(clean)]
                        c.require([float(r["threshold"]) for r in subset] == [i/100 for i in range(101)], "Threshold grid/order mismatch")
                        selected = max(subset, key=lambda r: float(r["tuning_rouge1_f1"]))
                        c.require(float(selected["threshold"]) == receipt["thresholds"][f"b{int(block)}_c{int(clean)}"], "Threshold selection mismatch")
    if final:
        import report
        _, examples, arrays = report.load_arrays()
        winners = report.select_winners(report.aggregate(examples, arrays))
        c.require(winners == c.read(c.OUT / "selected_configurations.json"), "Combined winner selection changed")
        notes = c.read(c.OUT / "review/qualitative_review.json")
        c.require([r["id"] for r in notes["notes"]] == sample["ids"], "Final30-document review incomplete")
        c.require(len(c.read(c.OUT / "review/revealed_packets.json")) == 60, "Missing revealed model examples")
        for name in ("laporan_dosen.md", "teacher_response.csv", "aggregate_metrics.csv", "paired_intervals.csv", "review/before_after_examples.md",
                     "review/qualitative_review.md", "charts/architecture.png", "charts/decoder_precision_recall.png", "charts/oracle_position_strata.png"):
            c.require((c.OUT / name).stat().st_size > 0, f"Missing deliverable: {name}")
        responses = list(csv.DictReader((c.OUT / "teacher_response.csv").open(encoding="utf-8")))
        c.require(len(responses) == 11, "Not all teacher proposals have results")
    result = {"status": "verified", "training_runs": 30, "evaluated_cells": 240, "document_predictions": total_predictions,
              "review_ids": 30, "final_report_verified": final, "test_evaluated": False, "cohort_changed": False}
    c.write(c.OUT / "verification.json", result)
    (c.OUT / "source/reporting").mkdir(exist_ok=True, parents=True)
    shutil.copy2(__file__, c.OUT / "source/reporting/verify.py")
    if final:
        c.write(c.OUT / "checksums.json", {str(p.relative_to(c.OUT)).replace("\\", "/"): c.sha256(p)
                for p in sorted(c.OUT.rglob("*")) if p.is_file() and p.name != "checksums.json"})
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true")
    verify(parser.parse_args().final)
