"""Audit both completed paired E024 runs and independently rescore predictions."""
import json
from pathlib import Path

import numpy as np
from rouge_score import rouge_scorer
import torch

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/E024/flag-pilot-s42"
LOCK = ROOT / "datasets/locks/flag_e024_comparison_train1000_dev500"
SOURCE = ROOT / "data/liputan6/source/Liputan6/liputan6/liputan6_data/canonical/dev"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    report = read(RUN / "comparison_report.json")
    manifest = read(RUN / "split_manifest.json")
    assert report["status"] == "completed"
    assert manifest == read(LOCK / "split_manifest.json")
    assert len(manifest["train"]) == 1000 and len(manifest["dev"]) == 500
    assert not set(manifest["train"]) & set(manifest["dev"])
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    configs, scores = {}, {}
    for arm in ("original", "hybrid"):
        folder = RUN / arm
        summary = read(folder / "training_summary.json")
        config = read(folder / "config.json")
        history = read(folder / "history.json")
        checkpoint = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        predictions = [json.loads(line) for line in (folder / "dev_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
        assert summary["status"] == "completed" and len(history) == summary["epochs"] == 10
        assert [p["id"] for p in predictions] == manifest["dev"]
        assert read(folder / "split_manifest.json") == manifest
        assert summary["test_evaluated"] is False
        assert checkpoint["epoch"] == summary["best_epoch"]
        assert checkpoint["config"] == config
        assert sum(v.numel() for k, v in checkpoint["state_dict"].items()) == 534273
        best, best_epoch = -1.0, None
        for row in history:
            if row["dev"]["rouge1_f1"] > best + 1e-12:
                best, best_epoch = row["dev"]["rouge1_f1"], row["epoch"]
        assert best_epoch == summary["best_epoch"]
        aggregate = {k: 0.0 for k in ("rouge1_f1", "rouge2_f1", "rougeL_f1")}
        for prediction in predictions:
            document = read(SOURCE / f"{prediction['id']}.json")
            sentences = [" ".join(w) for w in document["clean_article"]]
            indices = prediction["selected_sentences"]
            assert indices == sorted(set(indices)) and 0 < len(indices) <= 2
            assert all(type(i) is int and 0 <= i < len(sentences) for i in indices)
            summary_text = " ".join(sentences[i] for i in indices)
            assert summary_text == prediction["summary"]
            reference = " ".join(" ".join(w) for w in document["clean_summary"])
            for key, value in scorer.score(reference, summary_text).items():
                name = key + "_f1"
                assert abs(value.fmeasure-prediction[name]) < 1e-12
                aggregate[name] += value.fmeasure
        for key in aggregate:
            aggregate[key] /= 500
            assert abs(aggregate[key]-summary["dev_metrics"][key]) < 1e-12
            assert abs(aggregate[key]-checkpoint["dev_metrics"][key]) < 1e-12
        configs[arm], scores[arm] = config, aggregate
    for key in ("model", "training", "oracle", "selection", "position_encoding"):
        assert configs["original"][key] == configs["hybrid"][key]
    assert configs["original"]["execution"]["labels_sha256"] == configs["hybrid"]["execution"]["labels_sha256"]
    assert configs["original"]["execution"]["initial_state_sha256"] == configs["hybrid"]["execution"]["initial_state_sha256"]
    for key, value in report["delta_hybrid_minus_original_rouge_points"].items():
        assert abs(value-(scores["hybrid"][key]-scores["original"][key])*100) < 1e-12
    result = {"passed": True, "documents_per_arm": 500, "epochs_per_arm": 10,
              "independently_rescored": scores, "paired_protocol_checks": "same model, initial weights, labels, training hyperparameters, oracle, positions and decoding"}
    output = ROOT / "artifacts/E024/flag-pilot/comparison-audit"
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
