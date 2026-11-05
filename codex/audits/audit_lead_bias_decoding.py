"""Audit the historical paired dev1000 export and compare frozen decoders.

Run with conda run --name generate_amr python codex/audits/audit_lead_bias_decoding.py.
No training, cohort construction, feature preparation, or historical writes.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform

import numpy as np
from rouge_score import rouge_scorer
import torch

import export_flag_validation_predictions as export
from experiment_paths import resolve_recorded_path

ROOT = export.ROOT
ARMS = ("original", "hybrid")
METHODS = ("baseline", "top1", "threshold", "lead1", "lead2")
SOURCE = export.OUTPUT / "predictions.json"
OUTPUT = ROOT / "artifacts/E024/flag-pilot/decoder-audit"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def decode(logits, sentences, choose, top_k=2, threshold=None):
    values = torch.as_tensor(logits, dtype=torch.float64)
    if values.ndim != 1 or not len(sentences) or len(values) != len(sentences):
        raise ValueError("Empty or mismatched sentence logits")
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite sentence logits")
    chosen = choose(values, sentences, top_k=top_k, block_trigrams=True)
    if threshold is None:
        return chosen
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid threshold")
    first = choose(values, sentences, top_k=1, block_trigrams=True)[0]
    scores = values.sigmoid().tolist()
    return [i for i in chosen if i == first or scores[i] >= threshold]


def best_threshold(scores):
    # max returns the first equal maximum: ascending grid breaks ties downward.
    return max(range(len(scores)), key=scores.__getitem__) / 100


def selection_metrics(selected, gold):
    predicted, target = set(selected), set(gold)
    hits = len(predicted & target)
    precision = hits / len(predicted) if predicted else 0.0
    recall = hits / len(target) if target else 0.0
    return {"sentence_precision": precision, "sentence_recall": recall,
            "sentence_f1": 2 * hits / (len(predicted) + len(target)) if predicted or target else 1.0,
            "exact_set_accuracy": float(predicted == target), "sentence_count": float(len(predicted)),
            "lead12_frequency": float(predicted == {0, 1}),
            "lead12_correct": float(predicted == target == {0, 1})}


def aggregate(rows):
    if not rows:
        return {}
    result = {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}
    frequency = result["lead12_frequency"]
    correct = result.pop("lead12_correct")
    result["lead12_precision"] = correct / frequency if frequency else None
    return result


def bootstrap(candidate, baseline, replicates=2000):
    require(len(candidate) == len(baseline) > 0, "Paired bootstrap size mismatch")
    rng = np.random.default_rng(42)
    indices = rng.integers(0, len(candidate), size=(replicates, len(candidate)))
    point, reference = aggregate(candidate), aggregate(baseline)
    result = {}
    for key in point:
        if key == "lead12_precision":
            ratios = []
            for rows in (candidate, baseline):
                numerator = np.array([r["lead12_correct"] for r in rows])[indices].sum(axis=1)
                denominator = np.array([r["lead12_frequency"] for r in rows])[indices].sum(axis=1)
                ratios.append(np.divide(numerator, denominator, out=np.full(replicates, np.nan), where=denominator > 0))
            samples = ratios[0] - ratios[1]
        else:
            delta = np.array([c[key] - b[key] for c, b in zip(candidate, baseline)])
            samples = delta[indices].mean(axis=1)
        finite = samples[np.isfinite(samples)]
        result[key] = {"delta": point[key] - reference[key] if point[key] is not None and reference[key] is not None else None,
                       "low": float(np.quantile(finite, .025)) if len(finite) else None,
                       "high": float(np.quantile(finite, .975)) if len(finite) else None,
                       "valid_replicates": len(finite)}
    return result


def verify_baseline(old, current):
    require(old["selected_sentences"] == current["selected_sentences"] and old["summary"] == current["summary"],
            "Baseline sentence/summary mismatch")
    for key in ("rouge1_f1", "rouge2_f1", "rougeL_f1"):
        require(abs(old[key] - current[key]) <= 1e-12, f"Baseline metric mismatch: {key}")


def preflight(source):
    old = export.files.read_json(source)
    manifest_path = export.LOCK / "split_manifest.json"
    lock_path = export.LOCK / "lock.json"
    manifest, lock = export.files.read_json(manifest_path), export.files.read_json(lock_path)
    report_path = export.INPUTS / "export_inputs.json"
    report = export.files.read_json(report_path)
    require(old["documents"] == len(old["rows"]) == len(manifest["dev"]) == 1000, "Expected exact historical dev1000")
    require(len(set(manifest["dev"])) == 1000, "Duplicate cohort IDs")
    require([r["id"] for r in old["rows"]] == manifest["dev"], "Historical export order mismatch")
    require([r["doc_id"] for r in lock["dev_inputs"]] == manifest["dev"], "Lock input order mismatch")
    require([r["doc_id"] for r in report["documents"]] == manifest["dev"], "Graph report order mismatch")
    manifest_hash, lock_hash = export.files.sha256(manifest_path), export.files.sha256(lock_path)
    require(old["manifest_sha256"] == report["manifest_sha256"] == lock["manifest_sha256"] == manifest_hash,
            "Historical manifest checksum mismatch")
    require(old["inputs_report_sha256"] == export.files.sha256(report_path), "Input report checksum mismatch")
    require(report["lock_sha256"] == lock_hash, "Input lock checksum mismatch")
    require(export.files.read_json(export.INPUTS / "split_manifest.json") == manifest, "Bundle manifest mismatch")
    require(export.files.sha256(export.INPUTS / "lock.json") == lock_hash, "Bundle lock mismatch")
    full = export.files.read_json(export.files.PARENT_LOCK / "split_manifest.json")
    previous = export.files.read_json(export.prep.LOCK / "split_manifest.json")
    require(manifest["dev"] == full["dev"][:1000] and manifest["dev"][:500] == previous["dev"], "Parent dev membership mismatch")
    require(manifest["train"] == previous["train"] and manifest["test"] == full["test"], "Historical train/test membership mismatch")
    require(not set(manifest["train"]) & set(manifest["dev"]), "Train/dev overlap")
    parent = export.files.read_json(export.adapter.REFERENCE / "config.json")
    for ordinal, row in enumerate(old["rows"]):
        sentences, gold = row["sentences"], row["gold_sentence_indices"]
        require(bool(sentences) and gold == sorted(set(gold)) and all(type(i) is int and 0 <= i < len(sentences) for i in gold),
                f"Invalid gold indices: {row['id']}")
        _, recalculated = export.adapter.oracle((row["id"], sentences, row["reference"], parent["oracle"]))
        require(gold == recalculated, f"Recomputed oracle mismatch: {row['id']}")
        mapping = export.files.read_json(export.INPUTS / "dev" / f"{row['id']}.nodes.json")
        require([n["index"] for n in mapping["nodes"]] == list(range(len(mapping["nodes"]))), "Invalid node index order")
        sentence_nodes = [n for n in mapping["nodes"] if n["type"] == "sentence"]
        require(mapping["sentence_count"] == len(sentences) == len(sentence_nodes), "Sentence node count mismatch")
        require([n["sentence_index"] for n in sentence_nodes] == list(range(len(sentences))), "Sentence node order mismatch")
        if (ordinal + 1) % 100 == 0:
            print(f"Verified historical labels/mappings {ordinal + 1}/1000", flush=True)
    return old, manifest, lock, report


def infer(old, manifest, lock, report):
    runs = {resolve_recorded_path(c["path"]).parent.parent for c in old["checkpoints"].values()}
    require(len(runs) == 1, "Expected paired checkpoint directory")
    run = runs.pop()
    for arm in ARMS:
        require(export.files.sha256(run / arm / "best.pt") == old["checkpoints"][arm]["sha256"], "Export checkpoint checksum mismatch")
    captured = {row["id"]: {} for row in old["rows"]}

    def collect(doc, arm, logits):
        require(arm not in captured[doc], "Repeated prediction")
        captured[doc][arm] = logits.tolist()

    current = export.evaluate(manifest, lock, report, run, on_prediction=collect)
    require(len(current["rows"]) == 1000, "Inference row count mismatch")
    for old_row, row in zip(old["rows"], current["rows"]):
        for key in ("id", "sentences", "reference", "gold_sentence_indices"):
            require(old_row[key] == row[key], f"Export field mismatch: {key}")
        for arm in ARMS:
            verify_baseline(old_row[arm], row[arm])
            require(len(captured[row["id"]][arm]) == len(row["sentences"]), "Logits count mismatch")
    return captured


def audit_counts(rows):
    counts = Counter(tuple(r["gold_sentence_indices"]) for r in rows)
    result = {"gold_exact_12": counts[(0, 1)], "gold_exact_1": counts[(0,)], "gold_exact_2": counts[(1,)],
              "gold_single": sum(v for k, v in counts.items() if len(k) == 1),
              "gold_other": sum(v for k, v in counts.items() if k not in ((0, 1), (0,), (1,)))}
    for arm in ARMS:
        predicted = [r for r in rows if set(r[arm]["selected_sentences"]) == {0, 1}]
        result[f"{arm}_predicted_12"] = len(predicted)
        result[f"{arm}_correct_12"] = sum(r["gold_sentence_indices"] == [0, 1] for r in predicted)
    expected = dict(zip(result, (113, 78, 43, 169, 766, 677, 85, 532, 60)))
    return {k: {"observed": v, "image": expected[k], "difference": v - expected[k]} for k, v in result.items()}


def experiments(old, captured):
    choose, _ = export.paired.decoder(export.adapter.REFERENCE)
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    cached = {}

    def outcome(ordinal, selected):
        key = ordinal, tuple(selected)
        if key not in cached:
            row = old["rows"][ordinal]
            summary = " ".join(row["sentences"][i] for i in selected)
            metrics = selection_metrics(selected, row["gold_sentence_indices"])
            for name, score in scorer.score(row["reference"], summary).items():
                metrics.update({f"{name}_precision": score.precision, f"{name}_recall": score.recall, f"{name}_f1": score.fmeasure})
            cached[key] = {"selected_sentences": selected, "summary": summary, "metrics": metrics}
        return cached[key]

    thresholds, tuning = {}, []
    for arm in ARMS:
        scores = []
        for grid in range(101):
            values = []
            for ordinal, row in enumerate(old["rows"][:500]):
                selected = decode(captured[row["id"]][arm], row["sentences"], choose, threshold=grid / 100)
                values.append(outcome(ordinal, selected)["metrics"]["rouge1_f1"])
            score = float(np.mean(values))
            scores.append(score)
            tuning.append({"arm": arm, "threshold": grid / 100, "tuning_macro_rouge1_f1": score})
        thresholds[arm] = best_threshold(scores)
        print(f"Threshold selected on first500: {arm}={thresholds[arm]:.2f}", flush=True)
    rows = []
    for ordinal, original in enumerate(old["rows"]):
        row = {k: original[k] for k in ("id", "sentences", "reference", "gold_sentence_indices")}
        row["partition"] = "tuning" if ordinal < 500 else "exploratory"
        row["models"] = {}
        for arm in ARMS:
            logits = captured[row["id"]][arm]
            selections = {"baseline": decode(logits, row["sentences"], choose),
                          "top1": decode(logits, row["sentences"], choose, 1),
                          "threshold": decode(logits, row["sentences"], choose, threshold=thresholds[arm]),
                          "lead1": [0], "lead2": list(range(min(2, len(row["sentences"]))))}
            results = {name: outcome(ordinal, selected) for name, selected in selections.items()}
            base = results["baseline"]
            verify_baseline(original[arm], dict(base, **{k: base["metrics"][k] for k in ("rouge1_f1", "rouge2_f1", "rougeL_f1")}))
            row["models"][arm] = {"logits": logits, "sigmoid_scores": torch.tensor(logits, dtype=torch.float64).sigmoid().tolist(),
                                    "decoders": results}
        rows.append(row)
    return rows, thresholds, tuning


def tables(rows):
    groups = {"all": lambda r: True, "gold_exact_12": lambda r: r["gold_sentence_indices"] == [0, 1],
              "gold_not_exact_12": lambda r: r["gold_sentence_indices"] != [0, 1]}
    for count in sorted({len(r["gold_sentence_indices"]) for r in rows}):
        groups[f"gold_count_{count}"] = lambda r, count=count: len(r["gold_sentence_indices"]) == count
    summary, intervals = [], []
    for partition in ("tuning", "exploratory", "all_descriptive"):
        subset = [r for r in rows if partition == "all_descriptive" or r["partition"] == partition]
        for group, predicate in groups.items():
            members = [r for r in subset if predicate(r)]
            for arm in ARMS:
                for method in METHODS:
                    metrics = [r["models"][arm]["decoders"][method]["metrics"] for r in members]
                    summary.append(dict(partition=partition, group=group, documents=len(members), arm=arm, decoder=method, **aggregate(metrics)))
        if partition == "exploratory":
            for arm in ARMS:
                baseline = [r["models"][arm]["decoders"]["baseline"]["metrics"] for r in subset]
                for method in METHODS:
                    candidate = [r["models"][arm]["decoders"][method]["metrics"] for r in subset]
                    for metric, interval in bootstrap(candidate, baseline).items():
                        intervals.append(dict(arm=arm, decoder=method, metric=metric, **interval))
    return summary, intervals


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def markdown(counts, thresholds, summary, intervals):
    lines = ["# Audit LEAD bias dan eksperimen decoding", "",
             "Checkpoint historis train1000/dev500; tanpa retraining, perubahan arsitektur, atau pembersihan teks.",
             "500 dokumen pertama untuk tuning threshold; 500 berikutnya untuk evaluasi eksploratif. Seluruh 1000 sudah pernah dilihat.", "",
             "## Audit angka gambar", "", "Indeks pada laporan satu-based; JSON tetap zero-based. Label adalah greedy ROUGE oracle, bukan anotasi manusia.",
             "Kategori exact {1}, exact {2} termasuk dalam seluruh label satu kalimat; gold_other mengecualikan tiga kategori exact.", "",
             "| Statistik | Gambar | Terukur | Selisih |", "|---|---:|---:|---:|"]
    lines += [f"| {key} | {v['image']} | {v['observed']} | {v['difference']} |" for key, v in counts.items()]
    lines += ["", "## Hasil evaluasi eksploratif (500 dokumen)", "",
              f"Threshold original={thresholds['original']:.2f}; hybrid={thresholds['hybrid']:.2f}. Dipilih terpisah pada grid 0.00–1.00, langkah 0.01; tie memilih nilai terkecil.",
              "Sigmoid diperlakukan sebagai skor, bukan probabilitas terkalibrasi. Minimum satu kalimat; maksimum dua; trigram blocking tetap berlaku.",
              "ROUGE dan sentence F1 pada tabel berskala 0–100; CSV menyimpan 0–1. Jumlah kalimat adalah rerata.", "",
              "| Model | Decoder | R1 F1 | R2 F1 | RL F1 | Sentence F1 | Kalimat | LEAD-2 % |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in summary:
        if r["partition"] == "exploratory" and r["group"] == "all":
            lines.append(f"| {r['arm']} | {r['decoder']} | {100*r['rouge1_f1']:.3f} | {100*r['rouge2_f1']:.3f} | {100*r['rougeL_f1']:.3f} | {100*r['sentence_f1']:.3f} | {r['sentence_count']:.3f} | {100*r['lead12_frequency']:.1f} |")
    lines += ["", "## Selisih R1 F1 terhadap baseline", "", "Paired bootstrap percentile 95%, 2000 replikasi, seed 42; satuan poin pada skala 0–100.", ""]
    for r in intervals:
        if r["metric"] == "rouge1_f1" and r["decoder"] != "baseline":
            lines.append(f"- {r['arm']} / {r['decoder']}: {100*r['delta']:+.3f} [{100*r['low']:+.3f}, {100*r['high']:+.3f}].")
    lines += ["", "## Interpretasi dan batasan", "",
              "- Penurunan LEAD-2 saja bukan keberhasilan. Periksa ROUGE precision/recall/F1, pemilihan kalimat, dan breakdown pada metrics.csv.",
              "- Selisih bootstrap bersifat eksploratif; tidak dikoreksi untuk banyak perbandingan. Interval tidak mencakup variasi training seed atau pemilihan checkpoint.",
              "- Threshold memakai bagian dev yang sudah digunakan memilih checkpoint. Bagian evaluasi juga pernah dianalisis; ini bukan pengujian konfirmatori pada test yang belum dilihat.",
              "- M1/M2 berbeda pada fitur dan graf sekaligus; selisih antarmodel tidak mengisolasi efek FLAG atau adjacency saja.",
              "- Late position injection/positional dropout memerlukan eksperimen training terpisah; hasil decoding tidak membuktikan penyebab kausal positional bias.",
              "- Label oracle dibatasi maksimum dua kalimat. Empty oracle, bila ada, dilaporkan terpisah; precision/recall nol bila denominator nol.",
              "- lead12_precision adalah ketepatan bersyarat pada prediksi exact {1,2}; kosong bila tidak ada prediksi demikian. CI rasio hanya memakai replikasi dengan denominator positif pada kedua decoder.", "",
              "## Rekomendasi tindak lanjut", ""]
    for arm in ARMS:
        delta = next(r for r in intervals if r["arm"] == arm and r["decoder"] == "threshold" and r["metric"] == "rouge1_f1")
        if delta["low"] > 0:
            text = "Threshold menunjukkan peningkatan R1 eksploratif; validasi konfigurasi tetap pada evaluasi berikutnya sebelum adopsi."
        elif delta["high"] < 0:
            text = "Threshold menurunkan R1; pertahankan baseline untuk kualitas R1 dan evaluasi masalah posisi melalui ablation training terpisah."
        else:
            text = "Bukti peningkatan R1 dari threshold belum jelas; pertahankan baseline dan gunakan breakdown satu kalimat untuk menentukan prioritas berikutnya."
        lines.append(f"- {arm}: {text}")
    lines += ["- Bila melanjutkan training, bandingkan early/no/late position dengan decoder yang sama. Gunakan lock full-cohort 116663 untuk run full-cohort baru; pilot historis ini tetap terpisah.", "",
              "## Artefak dan reproduksi", "", "Jalankan `conda run --name generate_amr python codex/audits/audit_lead_bias_decoding.py` dengan direktori output baru (`--output`).",
              "`predictions_logits.json`: teks, label, logits, skor, pilihan, dan metrik per dokumen. `threshold_tuning.csv`: seluruh grid. `metrics.csv`: agregat dan breakdown. `bootstrap.csv`: semua interval. `provenance.json`: protokol dan checksum. `checksums.json`: checksum hasil.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Existing audit preserved; choose a new --output")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for frozen protocol-matched inference")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    old, manifest, lock, report = preflight(args.source)
    captured = infer(old, manifest, lock, report)
    rows, thresholds, tuning = experiments(old, captured)
    counts = audit_counts(old["rows"])
    summary, intervals = tables(rows)
    provenance = {"schema_version": "lead-bias-decoding-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
                  "source": str(args.source.resolve()), "source_sha256": export.files.sha256(args.source),
                  "manifest_sha256": old["manifest_sha256"], "checkpoints": old["checkpoints"],
                  "inputs_report_sha256": old["inputs_report_sha256"], "lock_sha256": report["lock_sha256"],
                  "script_sha256": export.files.sha256(__file__),
                  "exporter_sha256": export.files.sha256(Path(export.__file__)),
                  "parent_config_sha256": export.files.sha256(export.adapter.REFERENCE / "config.json"),
                  "packages": {p: version(p) for p in ("torch", "torch-geometric", "numpy", "scipy", "rouge-score")},
                  "python": platform.python_version(), "gpu": torch.cuda.get_device_name(0),
                  "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                  "hardware_settings": {"CUBLAS_WORKSPACE_CONFIG": os.environ["CUBLAS_WORKSPACE_CONFIG"],
                                        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                                        "cudnn_benchmark": torch.backends.cudnn.benchmark,
                                        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32},
                  "baseline_verified_documents": 1000, "baseline_tolerance": 1e-12,
                  "oracle_recomputed_documents": 1000, "thresholds": thresholds,
                  "threshold_grid": {"start": 0, "stop": 1, "step": .01, "tie_break": "smallest"},
                  "tuning": "first500; macro rouge1_f1", "evaluation": "remaining500 exploratory",
                  "bootstrap": {"replicates": 2000, "seed": 42, "interval": "paired percentile 95%", "unit": "document"},
                  "rouge": {"use_stemmer": False, "aggregation": "macro per-document", "scale": "0..1"},
                  "indices": "zero-based", "retrained": False, "test_evaluated": False, "cohort_changed": False,
                  "limitations": old["limitations"],
                  "execution_note": "Working in supplied checkout: required historical inputs and pipeline modules are untracked; only task files changed."}
    args.output.mkdir(parents=True, exist_ok=False)
    export.files.write_json(args.output / "predictions_logits.json", {"provenance": provenance, "audit_counts": counts, "rows": rows})
    export.files.write_json(args.output / "provenance.json", provenance)
    write_csv(args.output / "threshold_tuning.csv", tuning)
    write_csv(args.output / "metrics.csv", summary)
    write_csv(args.output / "bootstrap.csv", intervals)
    write_csv(args.output / "audit_counts.csv", [dict(statistic=k, **v) for k, v in counts.items()])
    (args.output / "report.md").write_text(markdown(counts, thresholds, summary, intervals), encoding="utf-8")
    export.files.write_json(args.output / "checksums.json", {p.name: export.files.sha256(p) for p in sorted(args.output.iterdir())})
    print(json.dumps({"output": str(args.output), "thresholds": thresholds, "audit_counts": counts}, indent=2), flush=True)


if __name__ == "__main__":
    main()
