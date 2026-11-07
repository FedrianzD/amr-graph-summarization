"""Train and compare paired E024 original-vs-hybrid runs on train1000/dev500."""
import argparse
import ast
import copy
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
from rouge_score import rouge_scorer
from scipy import sparse
import torch
from torch import nn
from torch_geometric.loader import DataLoader

import build_flag_adjacency as files
import prepare_flag_e024_comparison as preparation
import train_flag_e024 as adapter
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/liputan6
import project_layout  # noqa: E402
project_layout.add_script_dirs()
from project_layout import run_file  # noqa: E402

ROOT = files.ROOT
OUTPUT = ROOT / "experiments/E024/runs/flag-pilot-s42"


def decoder(reference):
    notebook = files.read_json(run_file(reference, "train_gcn.source.ipynb"))
    cell = next(c for c in notebook["cells"] if c.get("id") == "model-evaluation")
    text = "".join(cell["source"])
    definition = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "select_sentences")
    source = ast.get_source_segment(text, definition)
    scope = {"math": math}
    exec(compile(source, "frozen_e024_decoder.py", "exec"), scope)
    return scope["select_sentences"], source


def source_signature(sentences, reference, settings):
    return hashlib.sha256(json.dumps({"sentences": sentences, "reference": reference, "settings": settings},
                                    ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def load_inputs(args, parent, position):
    report = files.read_json(args.inputs / "comparison_inputs.json")
    manifest = files.read_json(args.inputs / "split_manifest.json")
    lock = files.read_json(args.inputs / "lock.json")
    if (manifest != files.read_json(preparation.LOCK / "split_manifest.json")
            or files.sha256(args.inputs / "split_manifest.json") != report["manifest_sha256"]
            or files.sha256(args.inputs / "lock.json") != report["lock_sha256"]):
        raise ValueError("Paired comparison lock mismatch")
    expected_parts = {p["name"]: p["sha256"] for p in files.read_json(run_file(args.reference_run, "bundle_manifest.json"))["parts"]}
    for part in report["original_parts_consumed"]:
        if expected_parts.get(part["name"]) != part["sha256"]:
            raise ValueError("Original features/adjacency are not the frozen E024 inputs")
    for name, expected in report["files_sha256"].items():
        if files.sha256(args.inputs / name) != expected:
            raise ValueError(f"Changed comparison input: {name}")
    train_bundle = Path(report["train_bundle"])
    if files.sha256(train_bundle / "bundle_manifest.json") != report["train_bundle_manifest_sha256"]:
        raise ValueError("Hybrid train bundle changed")
    hybrid_reports = {"train": files.read_json(train_bundle / "bundle_manifest.json")["documents"], "dev": report["documents"]}
    hybrid_roots = {"train": train_bundle, "dev": args.inputs}
    expected_sources = {"train": {r["doc_id"]: r for r in files.read_json(train_bundle / "cohort_lock.json")["documents"]},
                        "dev": {r["doc_id"]: r for r in lock["dev_inputs"]}}
    data = {arm: {} for arm in ("original", "hybrid")}
    labels, positive, negative = {}, 0, 0
    for split in ("train", "dev"):
        records = torch.load(args.inputs / f"original_{split}.pt", map_location="cpu", weights_only=True)
        if [str(r["id"]) for r in records] != manifest[split] or [r["doc_id"] for r in hybrid_reports[split]] != manifest[split]:
            raise ValueError(f"Paired {split} document order mismatch")
        original_examples, hybrid_examples = [], []
        labels[split] = []
        for ordinal, (row, new_record) in enumerate(zip(records, hybrid_reports[split]), 1):
            doc = str(row["id"])
            source_path = args.source_root / split / f"{doc}.json"
            if files.sha256(source_path) != expected_sources[split][doc]["source_json_sha256"]:
                raise ValueError(f"Canonical source changed: {split}/{doc}")
            source = files.read_json(source_path)
            sentences = [" ".join(w) for w in source["clean_article"]]
            reference = " ".join(" ".join(w) for w in source["clean_summary"])
            if (row["sentences"] != sentences or row["reference"] != reference
                    or row["oracle_signature"] != source_signature(sentences, reference, parent["oracle"])):
                raise ValueError(f"Original oracle/text mismatch: {doc}")
            gold = row["gold"]
            m = len(sentences)
            baseline_mapping = {"sentence_count": m, "nodes": [{"index": j, "type": "sentence", "sentence_index": j} for j in range(m)]}
            raw = row["embeddings"].numpy()
            original_adjacency = row["adjacency"].numpy()
            if not np.isfinite(raw).all() or not np.isfinite(original_adjacency).all() or np.any(original_adjacency < 0) or not np.allclose(original_adjacency, original_adjacency.T):
                raise ValueError(f"Invalid original matrices: {doc}")
            baseline_graph = adapter.make_graph(raw, sparse.csr_matrix(original_adjacency), baseline_mapping, gold, position)
            root = hybrid_roots[split] / split
            paths = {"adjacency": root / f"{doc}.adjacency.npz", "features": root / f"{doc}.features.npy",
                     "nodes": root / f"{doc}.nodes.json", "feature_sources": root / f"{doc}.feature_sources.json"}
            for kind, path in paths.items():
                if files.sha256(path) != new_record["files_sha256"][kind]:
                    raise ValueError(f"Changed hybrid {split}/{doc}/{kind}")
            mapping = files.read_json(paths["nodes"])
            features = np.load(paths["features"], allow_pickle=False)
            adjacency = sparse.load_npz(paths["adjacency"])
            if mapping["sentence_count"] != m or mapping["doc_id"] != doc or not np.isfinite(features).all() or not np.all(adjacency.data == 1) or (adjacency != adjacency.T).nnz:
                raise ValueError(f"Invalid hybrid matrices: {doc}")
            graph = adapter.make_graph(features, adjacency, mapping, gold, position)
            if not torch.equal(baseline_graph.y[baseline_graph.sentence_mask], graph.y[graph.sentence_mask]):
                raise ValueError(f"Paired sentence labels differ: {doc}")
            shared = {"id": doc, "sentences": sentences, "reference": reference, "gold": gold}
            original_examples.append(dict(shared, graph=baseline_graph))
            hybrid_examples.append(dict(shared, graph=graph))
            labels[split].append({"id": doc, "gold": gold, "oracle_signature": row["oracle_signature"]})
            if split == "train":
                positive += len(gold)
                negative += m-len(gold)
            if ordinal % 100 == 0:
                print(f"Verified paired {split} inputs {ordinal}/{len(records)}", flush=True)
        data["original"][split], data["hybrid"][split] = original_examples, hybrid_examples
    return data, labels, positive, negative, manifest, report


@torch.no_grad()
def evaluate(model, examples, pos_weight, choose):
    model.eval()
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    totals = {"rouge1_f1": 0.0, "rouge2_f1": 0.0, "rougeL_f1": 0.0, "loss": 0.0}
    predictions = []
    for example in examples:
        graph = example["graph"].clone().to("cuda")
        logits = model(graph)
        loss = adapter.sentence_loss(logits, graph, pos_weight).item()
        selected = choose(logits[graph.sentence_mask], example["sentences"], top_k=2, block_trigrams=True)
        summary = " ".join(example["sentences"][j] for j in selected)
        scores = {name + "_f1": value.fmeasure for name, value in scorer.score(example["reference"], summary).items()}
        for name, value in scores.items():
            totals[name] += value
        totals["loss"] += loss
        predictions.append({"id": example["id"], "selected_sentences": selected, "gold": example["gold"],
                            "summary": summary, **scores})
    return {"documents": len(examples), **{k: v/len(examples) for k, v in totals.items()}}, predictions


def state_hash(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def train_arm(args, arm, examples, parent, scorer_class, model_source, choose, pos, neg, labels_sha, manifest, expected_initial):
    output = args.output / arm
    output.mkdir()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = scorer_class(**parent["model"], variant="layernorm")
    initial_hash = state_hash(model)
    if expected_initial is not None and initial_hash != expected_initial:
        raise ValueError("Paired runs do not have identical initial model weights")
    model.to("cuda")
    if sum(p.numel() for p in model.parameters()) != 534273:
        raise ValueError("E024 model parameter count changed")
    config = copy.deepcopy(parent)
    config.update(train_documents=1000, dev_documents=500, split_manifest_sha256=files.sha256(args.inputs / "split_manifest.json"))
    config.update(source_root=str(args.source_root), training_selection="frozen paired comparison lock: existing factuality top1000 train and first500 locked dev",
                  score_column="prob_yes_factuality", factuality_csv="selection preserved in comparison lock",
                  feature_sentence_order="verified canonical sentence order and node-map supervision")
    if arm == "original":
        config["features"] = {split: str(args.inputs / f"original_{split}.pt") for split in ("train", "dev")}
        config["graph_policy"] = {"method": "original frozen SMATCH sentence adjacency"}
        config["feature_policy"] = {"method": "original frozen E024 sentence features, unchanged"}
    else:
        input_report = files.read_json(args.inputs / "comparison_inputs.json")
        train_root = Path(input_report["train_bundle"])
        config["features"] = {"train": str(train_root / "train"), "dev": str(args.inputs / "dev")}
        config["graph_policy"] = files.read_json(train_root / "bundle_manifest.json")["graph_policy"]
        config["feature_policy"] = input_report["feature_policy"]
    config["adjacency_root"] = copy.deepcopy(config["features"])
    config["training"].update(effective_pos_weight=neg/pos, positive_labels=pos, negative_labels=neg)
    config["execution"] = {"experiment": "E024_FLAG_PAIRED_COMPARISON", "arm": arm, "reference": "E024",
                           "initialization": "from scratch, identical initial weights across arms", "initial_state_sha256": initial_hash,
                           "labels_sha256": labels_sha, "reference_config_sha256": files.sha256(run_file(args.reference_run, "config.json")),
                           "comparison_inputs_sha256": files.sha256(args.inputs / "comparison_inputs.json"),
                           "runner_sha256": files.sha256(__file__), "checkpoint_policy": "best dev macro ROUGE1; best.pt only",
                           "adapter_sha256": files.sha256(adapter.__file__),
                           "test_evaluated": False, "dev_selection": "first500 in existing locked dev order"}
    config["representation"] = "original frozen SMATCH + original sentence embeddings" if arm == "original" else "no-wiki FLAG graph + hybrid contextual/processed-label BERT"
    config["supervision"] = "all sentence nodes only; other nodes excluded from loss and class weights"
    config["position_encoding"]["scope"] = "sentence nodes only; other node positional channels zero"
    config["packages"] = {p: version(p) for p in ("torch", "torch-geometric", "numpy", "rouge-score")}
    adapter.atomic_json(output / "config.json", config)
    adapter.atomic_json(output / "split_manifest.json", manifest)
    (output / "frozen_e024_model.py").write_text(model_source, encoding="utf-8")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=0.0)
    pos_weight = torch.tensor(neg/pos, dtype=torch.float32, device="cuda")
    loader = DataLoader([r["graph"] for r in examples["train"]], batch_size=16, shuffle=True,
                        generator=torch.Generator().manual_seed(42), num_workers=0)
    history, best, best_epoch, started = [], -1.0, None, time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    print(f"START {arm}: train=1000 dev=500 parameters=534273 pos_weight={neg/pos:.6f} GPU={torch.cuda.get_device_name(0)}", flush=True)
    for epoch in range(1, 11):
        model.train()
        total_loss = total_sentences = 0
        for number, graph in enumerate(loader, 1):
            graph = graph.to("cuda")
            optimizer.zero_grad(set_to_none=True)
            loss = adapter.sentence_loss(model(graph), graph, pos_weight)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            count = int(graph.sentence_mask.sum())
            total_loss += loss.item()*count
            total_sentences += count
            if number == 1 or number == len(loader):
                print(f"TRAIN {arm} epoch={epoch}/10 batch={number}/{len(loader)} loss={total_loss/total_sentences:.6f}", flush=True)
        metrics, predictions = evaluate(model, examples["dev"], pos_weight, choose)
        history.append({"epoch": epoch, "train_sentence_loss": total_loss/total_sentences, "dev": metrics})
        if metrics["rouge1_f1"] > best + 1e-12:
            best, best_epoch = metrics["rouge1_f1"], epoch
            temporary = output / "checkpoint.tmp"
            torch.save({"state_dict": model.state_dict(), "config": config, "epoch": epoch, "dev_metrics": metrics}, temporary)
            os.replace(temporary, output / "best.pt")
            adapter.atomic_json(output / "dev_metrics.json", {"checkpoint_epoch": epoch, "metrics": metrics})
            with (output / "dev_predictions.jsonl").open("w", encoding="utf-8") as stream:
                for row in predictions:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        adapter.atomic_json(output / "history.json", history)
        adapter.atomic_json(output / "training_summary.json", {"status": "running", "epochs_completed": epoch, "best_epoch": best_epoch})
        print(f"DEV {arm} epoch={epoch}: R1={metrics['rouge1_f1']*100:.4f} R2={metrics['rouge2_f1']*100:.4f} RL={metrics['rougeL_f1']*100:.4f}", flush=True)
    best_checkpoint = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    summary = {"status": "completed", "arm": arm, "epochs": 10, "best_epoch": best_epoch,
               "dev_metrics": best_checkpoint["dev_metrics"], "initial_state_sha256": initial_hash,
               "elapsed_seconds": time.monotonic()-started, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
               "gpu": torch.cuda.get_device_name(0), "test_evaluated": False, "checkpoint_sha256": files.sha256(output / "best.pt")}
    adapter.atomic_json(output / "training_summary.json", summary)
    print(f"COMPLETED {arm}: best epoch {best_epoch}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=preparation.OUTPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--reference-run", type=Path, default=adapter.REFERENCE)
    parser.add_argument("--source-root", type=Path, default=files.SOURCE)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Existing comparison preserved: {args.output}")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")
    args.output.mkdir(parents=True)
    import sys
    log = (args.output / "training.log").open("w", encoding="utf-8")
    class Tee:
        def __init__(self, stream): self.stream = stream
        def write(self, text): self.stream.write(text); log.write(text); log.flush()
        def flush(self): self.stream.flush(); log.flush()
    sys.stdout, sys.stderr = Tee(sys.stdout), Tee(sys.stderr)
    try:
        parent = files.read_json(run_file(args.reference_run, "config.json"))
        if (parent["execution"]["experiment"] != "E024" or parent["training"]["lr"] != 1e-4
                or parent["training"]["epochs"] != 10 or parent["training"]["seed"] != 42
                or parent["training"]["batch_size"] != 16 or parent["model"]["hidden"] != 256
                or parent["model"]["dropout"] != 0.3 or parent["training"]["weight_decay"] != 0.0
                or parent["training"]["gradient_clip"] != 1.0 or parent["training"]["patience"] != 0
                or parent["selection"] != {"top_k": 2, "block_trigrams": True}
                or version("rouge-score") != parent["oracle"]["rouge_score_version"]):
            raise ValueError("E024 reference protocol drift")
        scorer_class, position, model_source = adapter.reference_functions(args.reference_run)
        choose, decoder_source = decoder(args.reference_run)
        data, labels, positive, negative, manifest, inputs = load_inputs(args, parent, position)
        adapter.atomic_json(args.output / "sentence_labels.json", labels)
        adapter.atomic_json(args.output / "split_manifest.json", manifest)
        adapter.atomic_json(args.output / "comparison_inputs.json", inputs)
        (args.output / "run_flag_e024_comparison.source.py").write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")
        (args.output / "frozen_e024_decoder.py").write_text(decoder_source, encoding="utf-8")
        labels_sha = files.sha256(args.output / "sentence_labels.json")
        summaries = {}
        for arm in ("original", "hybrid"):
            summaries[arm] = train_arm(args, arm, data[arm], parent, scorer_class, model_source, choose,
                                       positive, negative, labels_sha, manifest,
                                       summaries.get("original", {}).get("initial_state_sha256"))
        delta = {key: (summaries["hybrid"]["dev_metrics"][key]-summaries["original"]["dev_metrics"][key])*100
                 for key in ("rouge1_f1", "rouge2_f1", "rougeL_f1")}
        report = {"status": "completed", "train_documents": 1000, "dev_documents": 500, "seed": 42,
                  "runs": summaries, "delta_hybrid_minus_original_rouge_points": delta,
                  "limitations": "Single seed, 500 fixed development documents used for checkpoint selection, no test evaluation; both graph and features change jointly, so effects cannot be attributed to adjacency alone.",
                  "completed_utc": datetime.now(timezone.utc).isoformat()}
        adapter.atomic_json(args.output / "comparison_report.json", report)
        lines = ["# E024 paired comparison: train1000/dev500", "", "Dev macro ROUGE F1 × 100 at each run's best dev ROUGE-1 checkpoint.", "",
                 "| Representation | Best epoch | ROUGE-1 | ROUGE-2 | ROUGE-L |", "|---|---:|---:|---:|---:|"]
        for arm, result in summaries.items():
            m = result["dev_metrics"]
            lines.append(f"| {arm} | {result['best_epoch']} | {m['rouge1_f1']*100:.4f} | {m['rouge2_f1']*100:.4f} | {m['rougeL_f1']*100:.4f} |")
        lines += [f"| hybrid − original | — | {delta['rouge1_f1']:+.4f} | {delta['rouge2_f1']:+.4f} | {delta['rougeL_f1']:+.4f} |", "", report["limitations"], ""]
        (args.output / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
        print("PAIRED E024 COMPARISON COMPLETED", flush=True)
        print("\n".join(lines), flush=True)
        sys.stdout, sys.stderr = sys.stdout.stream, sys.stderr.stream
        log.close()
        for folder in (args.output / "original", args.output / "hybrid", args.output):
            project_layout.organize_run(folder)  # sort files into checkpoint/, metrics/, ...
    except Exception as error:
        adapter.atomic_json(args.output / "comparison_report.json", {"status": "failed", "error": repr(error)})
        raise


if __name__ == "__main__":
    main()
