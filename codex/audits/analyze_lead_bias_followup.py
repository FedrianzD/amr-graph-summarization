"""Analyze existing paired logits by oracle stratum; prepare 24 review cases.

No inference, training, cohort construction, or historical artifact writes.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import statistics

import numpy as np
from rouge_score import rouge_scorer

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "artifacts/E024/flag-pilot/decoder-audit"
OUTPUT = ROOT / "artifacts/E024/flag-pilot/error-review"
ARMS = ("original", "hybrid")
EPSILON = 1e-12


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def groups(gold):
    result = ["all", "gold_exact_12" if gold == [0, 1] else "gold_not_exact_12", f"gold_count_{len(gold)}"]
    if gold and all(i >= 2 for i in gold):
        result.append("gold_nonlead_only")
    elif any(i >= 2 for i in gold) and any(i < 2 for i in gold):
        result.append("gold_mixed_early_later")
    elif gold:
        result.append("gold_early_only")
    return result


def ranking(logits, gold, selected):
    ranked = sorted(range(len(logits)), key=lambda i: (-logits[i], i))
    ranks = {index: ordinal + 1 for ordinal, index in enumerate(ranked)}
    nonlead = set(gold) - {0, 1}
    return {"mean_gold_rank": statistics.mean(ranks[i] for i in gold) if gold else None,
            "raw_top2_gold_recall": len(set(ranked[:2]) & set(gold)) / len(gold) if gold else None,
            "nonlead_gold_recall": len(set(selected) & nonlead) / len(nonlead) if nonlead else None}


def blocking_trace(logits, sentences):
    ranked = sorted(range(len(logits)), key=lambda i: (-logits[i], i))
    chosen, blocked, used = [], [], set()
    for i in ranked:
        words = sentences[i].lower().split()
        trigrams = set(zip(words, words[1:], words[2:]))
        shared = sorted(used & trigrams)
        if shared:
            blocked.append({"index": i, "shared_trigrams": [list(t) for t in shared]})
            continue
        chosen.append(i)
        used.update(trigrams)
        if len(chosen) == 2:
            break
    return sorted(chosen), blocked


def paired_interval(deltas, replicates=2000):
    values = np.asarray(deltas, dtype=float)
    require(len(values) > 0 and np.isfinite(values).all(), "Invalid paired differences")
    rng = np.random.default_rng(42)
    draws = values[rng.integers(0, len(values), (replicates, len(values)))].mean(axis=1)
    return {"delta": float(values.mean()), "low": float(np.quantile(draws, .025)), "high": float(np.quantile(draws, .975))}


def select_cases(records):
    selected, used = [], set()
    for arm in ARMS:
        for sign in (-1, 1):
            pool = [r for r in records if r["partition"] == "exploratory" and r["arm"] == arm
                    and r["delta_r1"] * sign > EPSILON and r["id"] not in used]
            require(len(pool) >= 6, f"Not enough distinct review cases for {arm}/{sign}")
            largest = sorted(pool, key=lambda r: (-abs(r["delta_r1"]), r["id"]))[:3]
            largest_ids = {r["id"] for r in largest}
            remaining = [r for r in pool if r["id"] not in largest_ids]
            median = statistics.median(r["delta_r1"] for r in remaining)
            typical = sorted(remaining, key=lambda r: (abs(r["delta_r1"] - median), r["id"]))[:3]
            for selection, examples in (("largest_gap", largest), ("near_median_gap", typical)):
                for row in examples:
                    selected.append(dict(row, selection=selection, case_number=len(selected) + 1))
                    used.add(row["id"])
    return selected


def load_verified(source):
    checks = read(source / "checksums.json")
    for name, expected in checks.items():
        require(Path(name).name == name and sha256(source / name) == expected, f"Changed input artifact: {name}")
    data = read(source / "predictions_logits.json")
    require(data["provenance"] == read(source / "provenance.json"), "Embedded provenance mismatch")
    original = read(data["provenance"]["source"])
    require(sha256(data["provenance"]["source"]) == data["provenance"]["source_sha256"], "Historical export changed")
    rows = data["rows"]
    require(len(rows) == 1000 and len({r["id"] for r in rows}) == 1000, "Expected unique dev1000")
    require([r["id"] for r in rows] == [r["id"] for r in original["rows"]], "Historical ID order changed")
    manifest = read(Path(original["lock_path"]) / "split_manifest.json")
    require(sha256(Path(original["lock_path"]) / "split_manifest.json") == data["provenance"]["manifest_sha256"], "Manifest hash mismatch")
    require([r["id"] for r in rows] == manifest["dev"], "Manifest ID order mismatch")
    for i, (row, old) in enumerate(zip(rows, original["rows"])):
        require(row["partition"] == ("tuning" if i < 500 else "exploratory"), "Partition changed")
        require(all(row[k] == old[k] for k in ("sentences", "reference", "gold_sentence_indices")), "Text/labels changed")
        for arm in ARMS:
            model = row["models"][arm]
            require(len(model["logits"]) == len(row["sentences"]) and all(math.isfinite(v) for v in model["logits"]), "Invalid logits")
            require(model["decoders"]["baseline"]["selected_sentences"] == old[arm]["selected_sentences"], "Baseline indices changed")
            require(model["decoders"]["baseline"]["summary"] == old[arm]["summary"], "Baseline text changed")
    return data


def records_from(data):
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    require(version("rouge-score") == data["provenance"]["packages"]["rouge-score"], "ROUGE package drift")
    records = []
    for row in data["rows"]:
        oracle = " ".join(row["sentences"][i] for i in row["gold_sentence_indices"])
        oracle_r1 = scorer.score(row["reference"], oracle)["rouge1"].fmeasure
        for arm in ARMS:
            decoders = row["models"][arm]["decoders"]
            base, lead = decoders["baseline"], decoders["lead2"]
            logits = row["models"][arm]["logits"]
            traced, blocked = blocking_trace(logits, row["sentences"])
            require(traced == base["selected_sentences"], "Traced decoder differs from frozen baseline")
            raw_top2 = sorted(sorted(range(len(logits)), key=lambda i: (-logits[i], i))[:2])
            raw_r1 = scorer.score(row["reference"], " ".join(row["sentences"][i] for i in raw_top2))["rouge1"].fmeasure
            record = {"id": row["id"], "arm": arm, "partition": row["partition"], "groups": groups(row["gold_sentence_indices"]),
                      "gold_count": len(row["gold_sentence_indices"]), "gold": row["gold_sentence_indices"],
                      "selected": base["selected_sentences"], "lead_selected": lead["selected_sentences"], "oracle_r1": oracle_r1,
                      "predicted_lead12": float(base["selected_sentences"] == [0, 1]),
                      "exact_set_accuracy": base["metrics"]["exact_set_accuracy"],
                      "model_sentence_f1": base["metrics"]["sentence_f1"], "lead_sentence_f1": lead["metrics"]["sentence_f1"],
                      "raw_top2": raw_top2, "raw_top2_r1": raw_r1,
                      "blocking_changed_selection": float(raw_top2 != base["selected_sentences"]),
                      "blocked": blocked, "blocked_gold": [b["index"] for b in blocked if b["index"] in row["gold_sentence_indices"]],
                      **ranking(row["models"][arm]["logits"], row["gold_sentence_indices"], base["selected_sentences"])}
            for name in ("rouge1", "rouge2", "rougeL"):
                for method, prediction in (("model", base), ("lead", lead)):
                    score = scorer.score(row["reference"], prediction["summary"])[name].fmeasure
                    require(abs(score - prediction["metrics"][name + "_f1"]) <= EPSILON, "Saved ROUGE mismatch")
                    record[f"{method}_{name}_f1"] = score
            record["delta_r1"] = record["model_rouge1_f1"] - record["lead_rouge1_f1"]
            record["blocking_delta_r1"] = record["model_rouge1_f1"] - raw_r1
            records.append(record)
    return records


def summarize(records):
    result = []
    for partition in ("tuning", "exploratory", "all_descriptive"):
        for arm in ARMS:
            members = [r for r in records if r["arm"] == arm and (partition == "all_descriptive" or r["partition"] == partition)]
            for group in dict.fromkeys(g for r in members for g in r["groups"]):
                subset = [r for r in members if group in r["groups"]]
                item = {"partition": partition, "arm": arm, "group": group, "documents": len(subset),
                        **paired_interval([r["delta_r1"] for r in subset]),
                        "wins": sum(r["delta_r1"] > EPSILON for r in subset), "losses": sum(r["delta_r1"] < -EPSILON for r in subset),
                        "ties": sum(abs(r["delta_r1"]) <= EPSILON for r in subset),
                        "different_selection": sum(r["selected"] != r["lead_selected"] for r in subset)}
                item.update({"blocking_" + k: v for k, v in paired_interval([r["blocking_delta_r1"] for r in subset]).items()})
                item.update(blocking_changed_documents=sum(bool(r["blocking_changed_selection"]) for r in subset),
                            blocking_rejected_gold_documents=sum(bool(r["blocked_gold"]) for r in subset),
                            blocking_improved_documents=sum(r["blocking_delta_r1"] > EPSILON for r in subset),
                            blocking_worsened_documents=sum(r["blocking_delta_r1"] < -EPSILON for r in subset))
                keys = ("model_rouge1_f1", "lead_rouge1_f1", "model_rouge2_f1", "lead_rouge2_f1", "model_rougeL_f1", "lead_rougeL_f1",
                        "oracle_r1", "predicted_lead12", "exact_set_accuracy", "model_sentence_f1", "lead_sentence_f1", "mean_gold_rank", "raw_top2_gold_recall", "nonlead_gold_recall", "raw_top2_r1")
                for key in keys:
                    values = [r[key] for r in subset if r[key] is not None]
                    item[key] = statistics.mean(values) if values else None
                    if key in ("mean_gold_rank", "raw_top2_gold_recall", "nonlead_gold_recall"):
                        item[key + "_documents"] = len(values)
                item["oracle_gap_model"] = item["oracle_r1"] - item["model_rouge1_f1"]
                item["oracle_gap_lead"] = item["oracle_r1"] - item["lead_rouge1_f1"]
                result.append(item)
    return result


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()} for row in rows)


def case_markdown(cases, data):
    lookup = {r["id"]: r for r in data["rows"]}
    lines = ["# Twenty-four purposive exploratory cases", "", "Three largest and three near-median gaps per model/direction; distinct documents. Not a prevalence sample. Indices below are one-based. Scores are raw logits, not calibrated probabilities.", ""]
    for case in cases:
        row = lookup[case["id"]]
        model = row["models"][case["arm"]]
        gold, selected = set(case["gold"]), set(case["selected"])
        ranked = sorted(range(len(row["sentences"])), key=lambda i: (-model["logits"][i], i))
        ranks = {i: j + 1 for j, i in enumerate(ranked)}
        lines += [f"## Case {case['case_number']:02d}: {case['arm']} / {case['id']}", "",
                  f"Selection: {case['selection']}; model minus LEAD-2 R1: {100*case['delta_r1']:+.3f} points.",
                  f"Oracle: {[i+1 for i in sorted(gold)]}; model: {[i+1 for i in sorted(selected)]}; LEAD-2: [1, 2].", "",
                  f"Raw top2: {[i+1 for i in case['raw_top2']]}; blocked (one-based index, shared trigrams): {[(b['index']+1, b['shared_trigrams']) for b in case['blocked']]}; blocking R1 delta: {100*case['blocking_delta_r1']:+.3f} points.", "",
                  "Reference: " + row["reference"], "", "Model: " + model["decoders"]["baseline"]["summary"], "",
                  "LEAD-2: " + model["decoders"]["lead2"]["summary"], "",
                  "Oracle: " + " ".join(row["sentences"][i] for i in sorted(gold)), "", "Article with sentence logits/ranks:", ""]
        for i, text in enumerate(row["sentences"]):
            flags = ",".join(name for name, condition in (("oracle", i in gold), ("model", i in selected), ("lead", i < 2)) if condition)
            lines.append(f"- S{i+1} (logit {model['logits'][i]:+.4f}; rank {ranks[i]}; {flags}): {text}")
        lines.append("")
    return "\n".join(lines)


def report_markdown(summary):
    lines = ["# Follow-up: model versus LEAD-2", "", "No new inference or training. Primary analysis: exploratory500. Tuning500 and all1000 are descriptive in strata.csv.", "",
             "## ROUGE-1 by oracle stratum", "", "Scores and deltas in points on a 0–100 scale. Delta = model minus LEAD-2. Paired percentile bootstrap 95%, 2000 draws, seed42 within each stratum.", "",
             "| Model | Stratum | N | Model R1 | LEAD-2 R1 | Delta [95% CI] | Wins/losses/ties |", "|---|---|---:|---:|---:|---|---|"]
    for r in summary:
        if r["partition"] == "exploratory":
            lines.append(f"| {r['arm']} | {r['group']} | {r['documents']} | {100*r['model_rouge1_f1']:.3f} | {100*r['lead_rouge1_f1']:.3f} | {100*r['delta']:+.3f} [{100*r['low']:+.3f}, {100*r['high']:+.3f}] | {r['wins']}/{r['losses']}/{r['ties']} |")
    lines += ["", "## Ranking diagnostics", "", "Recall is measured against greedy ROUGE oracle labels. Raw top2 is before trigram blocking; nonlead recall uses the actual baseline decoder and only oracle sentences at index >=3.", "",
              "| Model | Stratum | Gold mean rank | Raw top2 gold recall % | Nonlead gold recall % | Predicted LEAD-2 % |", "|---|---|---:|---:|---:|---:|"]
    for r in summary:
        if r["partition"] == "exploratory" and r["group"] in ("all", "gold_not_exact_12", "gold_nonlead_only", "gold_mixed_early_later"):
            nonlead = "n/a" if r["nonlead_gold_recall"] is None else f"{100*r['nonlead_gold_recall']:.1f}"
            rank = "n/a" if r["mean_gold_rank"] is None else f"{r['mean_gold_rank']:.2f}"
            lines.append(f"| {r['arm']} | {r['group']} | {rank} | {100*r['raw_top2_gold_recall']:.1f} | {nonlead} | {100*r['predicted_lead12']:.1f} |")
    lines += ["", "## Trigram blocking diagnostic", "", "Same logits: frozen baseline minus raw top2 without trigram blocking. This is a post-hoc diagnostic discovered during case review, not a tuned decoder recommendation.", "",
              "| Model | Changed /500 | Gold sentence rejected /500 | R1 delta [95% CI] | Improved / worsened |", "|---|---:|---:|---|---|"]
    for r in summary:
        if r["partition"] == "exploratory" and r["group"] == "all":
            lines.append(f"| {r['arm']} | {r['blocking_changed_documents']} | {r['blocking_rejected_gold_documents']} | {100*r['blocking_delta']:+.3f} [{100*r['blocking_low']:+.3f}, {100*r['blocking_high']:+.3f}] | {r['blocking_improved_documents']} / {r['blocking_worsened_documents']} |")
    lines += ["", "## Interpretation boundaries", "",
              "- Exact {1,2} oracle cases inherently favor LEAD-2 under the oracle objective. Their losses alone do not diagnose a positional shortcut.",
              "- Not-exact-{1,2} includes {1} and {2}; later-only and mixed groups distinguish genuinely later targets.",
              "- Oracle is greedy best-improvement ROUGE-1, capped at two sentences: an attainable comparator, not an exhaustive optimal upper bound or human annotation.",
              "- Intervals are exploratory, conditional on this fixed cohort/checkpoint; no multiplicity correction, no training-seed uncertainty.",
              "- Review selection intentionally includes large and typical wins/losses. Counts in those 24 cases must not be extrapolated to the cohort.",
              "- Sentence position, graph structure, feature quality, and pilot training size are not causally separated by saved predictions.", "",
              "## Artifacts", "", "`strata.csv`: R1/R2/RL, oracle gaps, win/loss/tie counts and ranking diagnostics. `document_diagnostics.csv`: per-document paired results. `cases.md` and `cases.json`: 24 distinct exploratory review packets. `qualitative_review.md`: written after reading the packets. `provenance.json` and `checksums.json`: provenance and integrity.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Existing follow-up preserved; choose a new output")
    data = load_verified(args.source)
    records = records_from(data)
    summary = summarize(records)
    cases = select_cases(records)
    args.output.mkdir(parents=True)
    write_csv(args.output / "strata.csv", summary)
    write_csv(args.output / "document_diagnostics.csv", records)
    write(args.output / "cases.json", cases)
    (args.output / "cases.md").write_text(case_markdown(cases, data), encoding="utf-8")
    (args.output / "report.md").write_text(report_markdown(summary), encoding="utf-8")
    write(args.output / "provenance.json", {"created_utc": datetime.now(timezone.utc).isoformat(), "script_sha256": sha256(__file__),
          "source": str(args.source.resolve()), "source_checksums_sha256": sha256(args.source / "checksums.json"),
          "source_predictions_sha256": sha256(args.source / "predictions_logits.json"), "source_provenance": data["provenance"],
          "python": platform.python_version(), "packages": {p: version(p) for p in ("numpy", "rouge-score")},
          "bootstrap": {"replicates": 2000, "seed": 42, "interval": "paired percentile95", "unit": "document"},
          "case_selection": "exploratory only; per model/direction: three largest gaps then three nearest remaining median; stable ID tie break; global unique document IDs",
          "metrics_scale": "0..1 except ranks/counts", "retrained": False, "inference_rerun": False, "cohort_changed": False})
    write(args.output / "checksums.json", {p.name: sha256(p) for p in sorted(args.output.iterdir())})
    print(json.dumps({"output": str(args.output), "cases": len(cases), "strata_rows": len(summary)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
