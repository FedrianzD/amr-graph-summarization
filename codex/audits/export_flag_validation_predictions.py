"""Evaluate frozen paired E024 checkpoints on locked dev documents.

Extends the existing 500-document selection cohort without retraining or
checkpoint reselection. JSON output is the source for the error-analysis XLSX.
"""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
from rouge_score import rouge_scorer
from scipy import sparse
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts/liputan6'))

import build_flag_adjacency as files
import build_flag_bert_features as bert
import build_flag_hybrid_bert_features as hybrid
import prepare_flag_e024_comparison as prep
import run_flag_e024_comparison as paired
import train_flag_e024 as adapter

ROOT = files.ROOT
LOCK = ROOT / "datasets/locks/flag_e024_error_analysis_dev1000"
INPUTS = ROOT / "data/liputan6/flag_e024_error_analysis_dev1000"
OUTPUT = ROOT / "artifacts/E024/flag-pilot/dev1000-predictions"
DEV_LIMIT = 1000


def freeze_cohort():
    full = files.read_json(files.PARENT_LOCK / "split_manifest.json")
    previous = files.read_json(prep.LOCK / "split_manifest.json")
    dev_ids = full["dev"] if DEV_LIMIT is None else full["dev"][:DEV_LIMIT]
    manifest = {"train": previous["train"], "dev": dev_ids, "test": full["test"]}
    assert len(set(dev_ids)) == len(dev_ids) >= 1000 and dev_ids[:500] == previous["dev"]
    assert not set(manifest["train"]) & set(manifest["dev"])
    db = files.connect(files.DATABASE.with_name("dev.sqlite"))
    try:
        records = [dict(files.document_inputs(db, files.SOURCE, doc, split="dev")[1], split="dev")
                   for doc in manifest["dev"]]
    finally:
        db.close()
    if LOCK.exists():
        receipt = files.read_json(LOCK / "lock.json")
        if (files.read_json(LOCK / "split_manifest.json") != manifest or receipt["dev_inputs"] != records
                or files.sha256(LOCK / "split_manifest.json") != receipt["manifest_sha256"]):
            raise ValueError("Export cohort or canonical inputs changed")
    else:
        LOCK.mkdir(parents=True)
        files.write_json(LOCK / "split_manifest.json", manifest)
        receipt = {"schema_version": "flag-e024-validation-export-lock-v1",
                   "created_utc": datetime.now(timezone.utc).isoformat(),
                   "manifest_sha256": files.sha256(LOCK / "split_manifest.json"),
                   "parent_full_manifest_sha256": files.sha256(files.PARENT_LOCK / "split_manifest.json"),
                   "parent_comparison_manifest_sha256": files.sha256(prep.LOCK / "split_manifest.json"),
                   "selection": f"First {len(dev_ids)} authoritative locked dev IDs, preserving order; first500 used for checkpoint selection, remaining documents additional evaluation; no retraining or checkpoint reselection",
                   "train_documents": 1000, "dev_documents": len(dev_ids), "test_evaluated": False,
                   "dev_inputs": records}
        files.write_json(LOCK / "lock.json", receipt)
    return manifest, receipt


def prepare_inputs(manifest, lock):
    if (INPUTS / "export_inputs.json").exists():
        report = files.read_json(INPUTS / "export_inputs.json")
        if report["manifest_sha256"] != files.sha256(LOCK / "split_manifest.json"):
            raise ValueError("Prepared inputs use a different cohort")
        return report
    if INPUTS.exists():
        raise FileExistsError(f"Incomplete output requires review: {INPUTS}")
    stage = INPUTS.with_name(INPUTS.name + ".preparing")
    if stage.exists():
        raise FileExistsError(f"Incomplete preparation preserved: {stage}")
    stage.mkdir(parents=True)
    args = SimpleNamespace(original_bundle=prep.ORIGINAL, source_root=files.SOURCE,
                           dev_database=files.DATABASE.with_name("dev.sqlite"),
                           train_bundle=hybrid.OUTPUT, model_dir=bert.MODEL_DIR, device="cuda", stride=64)
    consumed, counts = prep.original_subset(args, manifest, stage)
    # Reuse the exact first500 matrices consumed during checkpoint selection.
    reuse = ROOT / 'data/liputan6/flag_e024_error_analysis_dev1000' if DEV_LIMIT is None else prep.OUTPUT
    report_name = 'export_inputs.json' if DEV_LIMIT is None else 'comparison_inputs.json'
    previous = files.read_json(reuse / report_name)
    if files.sha256(reuse / "split_manifest.json") != previous["manifest_sha256"]:
        raise ValueError("Existing dev500 manifest changed")
    old_lock = files.read_json(reuse / "lock.json")
    reused_count = len(previous['documents'])
    if old_lock["dev_inputs"] != lock["dev_inputs"][:reused_count]:
        raise ValueError("Existing dev500 source inputs differ")
    # Bound RAM while retaining the exact graph/feature construction protocol.
    resources = bert.load_bert(args)
    documents, totals, model = [], {}, resources[3]
    from collections import Counter
    additional_totals = Counter()
    (stage / 'dev').mkdir()
    for start in range(reused_count, len(manifest['dev']), 100):
        stop = min(start + 100, len(manifest['dev']))
        chunk = stage / f'chunk_{start}_{stop}'
        chunk.mkdir()
        built, counts, model = prep.build_dev(args, {'dev': manifest['dev'][start:stop]},
                                              {'dev_inputs': lock['dev_inputs'][start:stop]}, chunk,
                                              model_resources=resources)
        documents.extend(built)
        additional_totals.update(counts)
        for path in (chunk / 'dev').iterdir():
            path.rename(stage / 'dev' / path.name)
        print(f'Prepared additional dev inputs: {stop}/{len(manifest["dev"])}', flush=True)
    totals = dict(additional_totals)
    del resources
    torch.cuda.empty_cache()
    if model != previous["model"]:
        raise ValueError("Additional dev BERT differs from existing dev500")
    for record in previous["documents"]:
        for kind, expected in record["files_sha256"].items():
            suffix = {"adjacency": "adjacency.npz", "features": "features.npy",
                      "nodes": "nodes.json", "feature_sources": "feature_sources.json"}[kind]
            src = reuse / "dev" / f"{record['doc_id']}.{suffix}"
            if files.sha256(src) != expected:
                raise ValueError(f"Changed original dev500 file: {src}")
            shutil.copy2(src, stage / "dev" / src.name)
    documents = previous["documents"] + documents
    if [r["doc_id"] for r in documents] != manifest["dev"]:
        raise ValueError("Prepared dev order mismatch")
    report = {"manifest_sha256": files.sha256(LOCK / "split_manifest.json"),
              "lock_sha256": files.sha256(LOCK / "lock.json"), "documents": documents,
              "original_parts_consumed": consumed, "original_counts": counts,
              "original_dev_sha256": files.sha256(stage / "original_dev.pt"),
              "model": model, "additional_dev_totals": totals,
              "reused_inputs_report_sha256": files.sha256(reuse / report_name),
              "reused_documents": reused_count,
              "feature_policy": hybrid.FEATURE_POLICY}
    files.write_json(stage / "export_inputs.json", report)
    shutil.copy2(LOCK / "split_manifest.json", stage / "split_manifest.json")
    shutil.copy2(LOCK / "lock.json", stage / "lock.json")
    stage.rename(INPUTS)
    return report


@torch.inference_mode()
def evaluate(manifest, lock, report, run, on_prediction=None):
    parent = files.read_json(adapter.REFERENCE / "config.json")
    if version("rouge-score") != parent["oracle"]["rouge_score_version"]:
        raise ValueError("ROUGE package drift")
    expected_parts = {p["name"]: p["sha256"] for p in files.read_json(adapter.REFERENCE / "bundle_manifest.json")["parts"]}
    for part in report["original_parts_consumed"]:
        if expected_parts[part["name"]] != part["sha256"]:
            raise ValueError("Original input does not match frozen E024 bundle")
    if files.sha256(INPUTS / "original_dev.pt") != report["original_dev_sha256"]:
        raise ValueError("Original dev tensor checksum changed")
    scorer_class, position, frozen_model = adapter.reference_functions(adapter.REFERENCE)
    choose, frozen_decoder = paired.decoder(adapter.REFERENCE)
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    models, checkpoints, old_predictions = {}, {}, {}
    for arm in ("original", "hybrid"):
        path = run / arm / "best.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        saved = files.read_json(run / arm / "training_summary.json")
        if files.sha256(path) != saved["checkpoint_sha256"] or checkpoint["epoch"] != saved["best_epoch"]:
            raise ValueError(f"Changed frozen checkpoint: {arm}")
        if (run / arm / "frozen_e024_model.py").read_text(encoding="utf-8") != frozen_model:
            raise ValueError("Frozen architecture differs from training")
        model = scorer_class(**checkpoint["config"]["model"], variant="layernorm")
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        models[arm] = model.cuda().eval()
        checkpoints[arm] = {"path": str(path.resolve()), "sha256": files.sha256(path), "epoch": checkpoint["epoch"]}
        old_predictions[arm] = [json.loads(s) for s in (run / arm / "dev_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    if (run / "frozen_e024_decoder.py").read_text(encoding="utf-8") != frozen_decoder:
        raise ValueError("Decoder differs from training")
    records = torch.load(INPUTS / "original_dev.pt", map_location="cpu", weights_only=True)
    if [str(r["id"]) for r in records] != manifest["dev"]:
        raise ValueError("Original dev order mismatch")
    rows = []
    for ordinal, (row, locked, graph_record) in enumerate(zip(records, lock["dev_inputs"], report["documents"])):
        doc = str(row["id"])
        source_path = files.SOURCE / "dev" / f"{doc}.json"
        if doc != locked["doc_id"] or doc != graph_record["doc_id"] or files.sha256(source_path) != locked["source_json_sha256"]:
            raise ValueError("Source identity/hash mismatch")
        source = files.read_json(source_path)
        sentences = [" ".join(words) for words in source["clean_article"]]
        reference = " ".join(" ".join(words) for words in source["clean_summary"])
        if (row["sentences"] != sentences or row["reference"] != reference
                or row["oracle_signature"] != paired.source_signature(sentences, reference, parent["oracle"])):
            raise ValueError("Source/reference/oracle mismatch")
        m = len(sentences)
        mapping = {"sentence_count": m, "nodes": [{"index": j, "type": "sentence", "sentence_index": j} for j in range(m)]}
        original_features, original_adj = row["embeddings"].numpy(), row["adjacency"].numpy()
        if not np.isfinite(original_features).all() or not np.isfinite(original_adj).all() or np.any(original_adj < 0) or not np.allclose(original_adj, original_adj.T):
            raise ValueError("Invalid original matrices")
        original = adapter.make_graph(original_features, sparse.csr_matrix(original_adj), mapping, row["gold"], position)
        paths = {"adjacency": INPUTS / "dev" / f"{doc}.adjacency.npz", "features": INPUTS / "dev" / f"{doc}.features.npy",
                 "nodes": INPUTS / "dev" / f"{doc}.nodes.json", "feature_sources": INPUTS / "dev" / f"{doc}.feature_sources.json"}
        for kind, path in paths.items():
            if files.sha256(path) != graph_record["files_sha256"][kind]:
                raise ValueError(f"Changed AMR input: {doc}/{kind}")
        mapping = files.read_json(paths["nodes"])
        features, adjacency = np.load(paths["features"], allow_pickle=False), sparse.load_npz(paths["adjacency"])
        if mapping["doc_id"] != doc or mapping["sentence_count"] != m or not np.isfinite(features).all() or not np.all(adjacency.data == 1) or (adjacency != adjacency.T).nnz:
            raise ValueError("Invalid AMR matrices")
        graphs = {"original": original, "hybrid": adapter.make_graph(features, adjacency, mapping, row["gold"], position)}
        output = {"id": doc, "validation_group": "Pemilihan checkpoint" if ordinal < 500 else "Validasi tambahan",
                  "reference": reference, "sentences": sentences, "url": source.get("url", ""),
                  "gold_sentence_indices": row["gold"], "amr_nodes": len(mapping["nodes"]),
                  "feature_sources": graph_record["feature_sources"]}
        for arm, graph in graphs.items():
            graph = graph.cuda()
            logits = models[arm](graph)
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite inference logits")
            if on_prediction is not None:
                on_prediction(doc, arm, logits[graph.sentence_mask].detach().cpu())
            indices = choose(logits[graph.sentence_mask], sentences, top_k=2, block_trigrams=True)
            summary = " ".join(sentences[j] for j in indices)
            scores = {name + "_f1": score.fmeasure for name, score in scorer.score(reference, summary).items()}
            output[arm] = {"summary": summary, "selected_sentences": indices, **scores}
            if ordinal < 500:
                old = old_predictions[arm][ordinal]
                if old["id"] != doc or old["summary"] != summary or old["selected_sentences"] != indices or any(abs(old[k] - v) > 1e-12 for k, v in scores.items()):
                    raise ValueError(f"First500 prediction changed: {arm}/{doc}")
        rows.append(output)
        if (ordinal + 1) % 100 == 0:
            print(f"Verified paired frozen-checkpoint predictions {ordinal+1}/{len(records)}", flush=True)
    metrics = {}
    for group, subset in (("Semua", rows), ("Pemilihan checkpoint", rows[:500]), ("Validasi tambahan", rows[500:])):
        metrics[group] = {arm: {key: float(np.mean([r[arm][key] for r in subset])) * 100
                               for key in ("rouge1_f1", "rouge2_f1", "rougeL_f1")} for arm in models}
    return {"schema_version": "flag-e024-error-analysis-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
            "documents": len(rows), "rows": rows, "metrics_f1_times100": metrics, "checkpoints": checkpoints,
            "manifest_sha256": files.sha256(LOCK / "split_manifest.json"), "lock_path": str(LOCK.resolve()),
            "rouge": {"package": "rouge-score", "version": version("rouge-score"), "use_stemmer": False,
                      "metrics": ["rouge1", "rouge2", "rougeL"], "aggregation": "Per-document F1, macro mean", "scale_in_rows": "0..1", "scale_in_workbook": "0..100"},
            "decoder": {"top_k": 2, "block_trigrams": True, "sentence_indices_json": "zero-based", "sentence_indices_workbook": "one-based"},
            "first500_match_saved_predictions": True, "retrained": False, "checkpoint_reselected": False, "test_evaluated": False,
            "script_sha256": files.sha256(__file__), "inputs_report_sha256": files.sha256(INPUTS / "export_inputs.json"),
            "limitations": "Both representations were trained on the same factuality-top1000 and checkpoint-selected on dev500. Remaining dev documents did not select checkpoints. Original uses frozen sentence-relation SMATCH + original sentence features; AMR uses no-wiki document/sentence/concept graph + hybrid BERT. Both graph and features change together."}


def main():
    global DEV_LIMIT, LOCK, INPUTS, OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=paired.OUTPUT)
    parser.add_argument('--all-dev', action='store_true', help='Evaluate every authoritative locked dev ID; preserve the earlier dev1000 export')
    args = parser.parse_args()
    if args.all_dev:
        DEV_LIMIT = None
        LOCK = ROOT / 'datasets/locks/flag_e024_error_analysis_dev_full'
        INPUTS = ROOT / 'data/liputan6/flag_e024_error_analysis_dev_full'
        OUTPUT = ROOT / 'artifacts/flag_e024_error_analysis_dev_full'
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for protocol-matched inference")
    if (OUTPUT / "predictions.json").exists():
        raise FileExistsError("Existing predictions preserved")
    manifest, lock = freeze_cohort()
    report = prepare_inputs(manifest, lock)
    result = evaluate(manifest, lock, report, args.run)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    files.write_json(OUTPUT / "predictions.json", result)
    print(json.dumps({"output": str(OUTPUT / "predictions.json"), "metrics": result["metrics_f1_times100"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
