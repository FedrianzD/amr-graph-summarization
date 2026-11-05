"""Prepare, train and evaluate the approved fixed-cohort LEAD-bias pilot.

conda run --name generate_amr python codex/experiments/lead_bias_study/study.py prepare
Then train, evaluate; use report.py to assemble the presentation artifacts.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import gzip
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random
import shutil
from types import SimpleNamespace
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
from scipy import sparse
import torch
from torch_geometric.loader import DataLoader

import core as c


def source_files():
    modules = (c, c.adapter, c.paired, c.exporter, c.previous)
    paths = [Path(module.__file__) for module in modules] + [Path(__file__)]
    paths += [c.ROOT / "scripts/liputan6/prepare_colab_all_amr.py", c.ROOT / "scripts/liputan6/build_flag_adjacency.py"]
    return {str(p.relative_to(c.ROOT)): c.sha256(p) for p in paths}


def graph_valid(graph, sentence_count):
    c.require(int(graph.sentence_mask.sum()) == sentence_count, "Sentence mask mismatch")
    c.require(torch.isfinite(graph.x).all() and torch.isfinite(graph.edge_weight).all(), "Nonfinite graph input")
    c.require(torch.count_nonzero(graph.x[~graph.sentence_mask, 768:]) == 0, "Position on a non-sentence node")


@torch.inference_mode()
def infer(model, examples):
    model.eval()
    output, offset = [], 0
    loader = DataLoader([r["graph"] for r in examples], batch_size=16, shuffle=False, num_workers=0)
    for batch in loader:
        batch = batch.to("cuda")
        all_values = model(batch)
        c.require(torch.isfinite(all_values).all(), "Nonfinite inference logits")
        values = all_values[batch.sentence_mask].detach().cpu().tolist()
        cursor = 0
        for example in examples[offset:offset + batch.num_graphs]:
            count = len(example["sentences"])
            output.append(values[cursor:cursor + count])
            cursor += count
        c.require(cursor == len(values), "Batched sentence order mismatch")
        offset += batch.num_graphs
    c.require(offset == len(examples), "Incomplete inference")
    return output


def prepare():
    if c.OUT.exists() or c.RUNS.exists():
        raise FileExistsError("Study outputs already exist; historical/new outputs are preserved")
    parent = c.read(c.adapter.REFERENCE / "config.json")
    c.require(version("rouge-score") == parent["oracle"]["rouge_score_version"], "ROUGE version drift")
    _, position, _ = c.adapter.reference_functions(c.adapter.REFERENCE)
    args = SimpleNamespace(inputs=c.paired.preparation.OUTPUT, reference_run=c.adapter.REFERENCE, source_root=c.exporter.files.SOURCE)
    paired, labels, positive, negative, train_manifest, training_report = c.paired.load_inputs(args, parent, position)
    old, manifest, lock, report = c.previous.preflight(c.previous.SOURCE)
    c.require(manifest["train"] == train_manifest["train"] and manifest["dev"][:500] == train_manifest["dev"], "Study cohort mismatch")
    c.verify_file(c.exporter.INPUTS / "original_dev.pt", report["original_dev_sha256"])
    expected_parts = {p["name"]: p["sha256"] for p in c.read(c.adapter.REFERENCE / "bundle_manifest.json")["parts"]}
    for part in report["original_parts_consumed"]:
        c.require(expected_parts.get(part["name"]) == part["sha256"], "Frozen original input lineage mismatch")
    dev = {arm: [] for arm in c.ARMS}
    rows = torch.load(c.exporter.INPUTS / "original_dev.pt", map_location="cpu", weights_only=True)
    c.require([str(r["id"]) for r in rows] == manifest["dev"], "Full pilot dev tensor order mismatch")
    for ordinal, (row, locked, record, exported) in enumerate(zip(rows, lock["dev_inputs"], report["documents"], old["rows"])):
        doc = str(row["id"])
        c.require(doc == locked["doc_id"] == record["doc_id"] == exported["id"], "Dev identity mismatch")
        source_path = c.exporter.files.SOURCE / "dev" / f"{doc}.json"
        c.verify_file(source_path, locked["source_json_sha256"])
        source = c.read(source_path)
        sentences = [" ".join(words) for words in source["clean_article"]]
        reference = " ".join(" ".join(words) for words in source["clean_summary"])
        c.require(row["sentences"] == sentences == exported["sentences"] and row["reference"] == reference == exported["reference"], "Canonical dev text mismatch")
        c.require(row["gold"] == exported["gold_sentence_indices"] and row["oracle_signature"] == c.paired.source_signature(sentences, reference, parent["oracle"]), "Dev labels mismatch")
        m = len(sentences)
        mapping = {"sentence_count": m, "nodes": [{"index": j, "type": "sentence", "sentence_index": j} for j in range(m)]}
        raw, adj = row["embeddings"].numpy(), row["adjacency"].numpy()
        c.require(np.isfinite(raw).all() and np.isfinite(adj).all() and np.all(adj >= 0) and np.allclose(adj, adj.T), "Invalid original dev graph")
        original = c.adapter.make_graph(raw, sparse.csr_matrix(adj), mapping, row["gold"], position)
        paths = {kind: c.exporter.INPUTS / "dev" / f"{doc}.{suffix}" for kind, suffix in (
            ("adjacency", "adjacency.npz"), ("features", "features.npy"), ("nodes", "nodes.json"), ("feature_sources", "feature_sources.json"))}
        for kind, path in paths.items():
            c.verify_file(path, record["files_sha256"][kind])
        mapping = c.read(paths["nodes"])
        features, adjacency = np.load(paths["features"], allow_pickle=False), sparse.load_npz(paths["adjacency"])
        c.require(mapping["doc_id"] == doc and mapping["sentence_count"] == m and np.isfinite(features).all()
                  and np.all(adjacency.data == 1) and (adjacency != adjacency.T).nnz == 0, "Invalid hybrid dev graph")
        hybrid = c.adapter.make_graph(features, adjacency, mapping, row["gold"], position)
        for arm, graph in (("original", original), ("hybrid", hybrid)):
            graph_valid(graph, m)
            if ordinal < 500:
                previous = paired[arm]["dev"][ordinal]
                c.require(previous["id"] == doc and torch.equal(previous["graph"].x, graph.x)
                          and torch.equal(previous["graph"].edge_index, graph.edge_index)
                          and torch.equal(previous["graph"].edge_weight, graph.edge_weight), "First500 prepared graph changed")
            dev[arm].append({"id": doc, "sentences": sentences, "reference": reference, "gold": row["gold"], "graph": graph})
        if (ordinal + 1) % 100 == 0:
            print(f"PREPARE matched dev {ordinal+1}/1000", flush=True)
    del rows
    train = {arm: paired[arm]["train"] for arm in c.ARMS}
    del paired
    for i, example in enumerate(train["original"]):
        _, gold = c.adapter.oracle((example["id"], example["sentences"], example["reference"], parent["oracle"]))
        c.require(gold == example["gold"], f"Recomputed training oracle mismatch: {example['id']}")
        for arm in c.ARMS:
            graph_valid(train[arm][i]["graph"], len(example["sentences"]))
            train[arm][i]["graph"].study_ordinal = torch.tensor([i], dtype=torch.long)
    gc.collect()
    # Reproduce the frozen historical predictions with the new early class.
    historical = {}
    for arm in c.ARMS:
        receipt = old["checkpoints"][arm]
        c.verify_file(receipt["path"], receipt["sha256"])
        checkpoint = torch.load(receipt["path"], map_location="cpu", weights_only=True)
        model = c.Scorer("early").cuda().eval()
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        values = infer(model, dev[arm])
        for example, logits, exported in zip(dev[arm], values, old["rows"]):
            selected = c.select(logits, example["sentences"], True)
            text = c.render(example["sentences"], selected)
            scores = c.SCORER.score(example["reference"], text)
            current = {"selected_sentences": selected, "summary": text,
                       **{name + "_f1": score.fmeasure for name, score in scores.items()}}
            c.previous.verify_baseline(exported[arm], current)
        threshold, _ = c.tune_threshold(dev[arm][:500], values[:500], True, False)
        c.require(threshold == {"original": .60, "hybrid": .61}[arm], "Historical threshold did not reproduce")
        historical[arm] = {"matched_documents": 1000, "threshold": threshold, "checkpoint": receipt}
        print(f"PREPARE historical {arm}: 1000 baseline matches, threshold={threshold:.2f}", flush=True)
        del model
    c.OUT.mkdir(parents=True)
    sampled = sorted(random.Random(42).sample(range(500, 1000), 30))
    sample_ids = [dev["original"][i]["id"] for i in sampled]
    c.write(c.OUT / "qualitative_ids.json", {"seed": 42, "sampling": "random.sample range(500,1000), sorted back to source order",
                                             "ids": sample_ids, "indices": sampled, "frozen_before_training": True})
    reference_only = [{k: dev["original"][i][k] for k in ("id", "reference", "sentences")} for i in sampled]
    c.write(c.OUT / "reference_only_packets.json", reference_only)
    c.write(c.OUT / "study_manifest.json", {"train": manifest["train"], "dev": manifest["dev"]})
    c.write(c.OUT / "sentence_labels.json", {"train": labels["train"], "dev": [{"id": r["id"], "gold": r["gold"]} for r in dev["original"]]})
    torch.save({"train": train, "dev": dev}, c.OUT / "prepared.pt")
    snapshot = c.OUT / "source"
    snapshot.mkdir()
    hashes = source_files()
    for relative in hashes:
        target = snapshot / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(c.ROOT / relative, target)
    protocol = {"schema_version": "lead-bias-pilot3seeds-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
                "seeds": list(c.SEEDS), "arms": list(c.ARMS), "variants": list(c.VARIANTS), "cells": c.CELL_NAMES,
                "train_documents": 1000, "dev_tuning": 500, "dev_exploratory": 500,
                "training": {"epochs": 10, "lr": 1e-4, "batch": 16, "hidden": 256, "dropout": .3, "weight_decay": 0, "clip": 1},
                "positive": positive, "negative": negative, "pos_weight": negative/positive,
                "checkpoint_selection": "first500 macro rouge1_f1, top2/block/raw, strict improvement; earliest tied epoch",
                "threshold": "per checkpoint/block/cleaner; first500 macro R1; grid0..1 step.01; smallest tie",
                "cleaner": c.PREFIX.pattern, "primary_cell": c.CELL_NAMES[0], "variant_priority": list(c.VARIANTS),
                "cohort_source_manifest_sha256": old["manifest_sha256"], "comparison_manifest_sha256": c.sha256(args.inputs / "split_manifest.json"),
                "comparison_inputs_sha256": c.sha256(args.inputs / "comparison_inputs.json"),
                "dev_inputs_sha256": c.sha256(c.exporter.INPUTS / "export_inputs.json"), "dev_lock_sha256": report["lock_sha256"],
                "historical_export_sha256": c.sha256(c.previous.SOURCE), "historical_reproduction": historical,
                "prepared_sha256": c.sha256(c.OUT / "prepared.pt"), "manifest_sha256": c.sha256(c.OUT / "study_manifest.json"),
                "labels_sha256": c.sha256(c.OUT / "sentence_labels.json"), "sample_sha256": c.sha256(c.OUT / "qualitative_ids.json"),
                "reference_packets_sha256": c.sha256(c.OUT / "reference_only_packets.json"), "sources": hashes,
                "packages": {p: version(p) for p in ("torch", "torch-geometric", "numpy", "scipy", "rouge-score")},
                "python": platform.python_version(), "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
                "cudnn": torch.backends.cudnn.version(), "torch_threads": torch.get_num_threads(),
                "hardware_settings": {"CUBLAS_WORKSPACE_CONFIG": os.environ["CUBLAS_WORKSPACE_CONFIG"],
                                      "cudnn_deterministic": torch.backends.cudnn.deterministic,
                                      "cudnn_benchmark": torch.backends.cudnn.benchmark,
                                      "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                                      "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32},
                "test_evaluated": False, "full_cohort_training": False, "cohort_changed": False,
                "interpretation": "Repeatedly examined exploratory dev; pilot only; changed model capacities; no new labels"}
    c.write(c.OUT / "protocol.json", protocol)
    print("PREPARE complete: frozen cohort, source snapshots, tensors, reference-only sample30", flush=True)


def load_prepared():
    protocol = c.read(c.OUT / "protocol.json")
    c.require(protocol["sources"] == source_files(), "Experiment implementation changed after protocol freeze")
    for name, key in (("prepared.pt", "prepared_sha256"), ("study_manifest.json", "manifest_sha256"),
                      ("sentence_labels.json", "labels_sha256"), ("qualitative_ids.json", "sample_sha256"),
                      ("reference_only_packets.json", "reference_packets_sha256")):
        c.verify_file(c.OUT / name, protocol[key])
    # Own locally produced, checksum-verified tensor cache (PyG Data objects).
    data = torch.load(c.OUT / "prepared.pt", map_location="cpu", weights_only=False)
    manifest = c.read(c.OUT / "study_manifest.json")
    for arm in c.ARMS:
        for split in ("train", "dev"):
            c.require([r["id"] for r in data[split][arm]] == manifest[split], "Prepared ID order changed")
    return protocol, data


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_path(seed, variant, arm):
    return c.RUNS / f"s{seed}" / variant / arm


def primary_score(examples, logits, cache):
    values = []
    for i, (example, scores) in enumerate(zip(examples, logits)):
        indices = c.select(scores, example["sentences"], True)
        key = i, tuple(indices)
        if key not in cache:
            cache[key] = c.SCORER.score(example["reference"], c.render(example["sentences"], indices))["rouge1"].fmeasure
        values.append(cache[key])
    return float(np.mean(values))


def train():
    protocol, data = load_prepared()
    cache = {}
    protocol_sha = c.sha256(c.OUT / "protocol.json")
    all_summaries = []
    for seed in c.SEEDS:
        for variant in c.VARIANTS:
            paired_initial = None
            for arm in c.ARMS:
                path = run_path(seed, variant, arm)
                if (path / "summary.json").exists():
                    saved = c.read(path / "summary.json")
                    c.require(saved["protocol_sha256"] == protocol_sha and saved["status"] == "completed", "Changed/incomplete saved run")
                    c.verify_file(path / "best.pt", saved["checkpoint_sha256"])
                    c.verify_file(path / "best_logits.json", saved["logits_sha256"])
                    c.require(paired_initial is None or paired_initial == saved["initial_state_sha256"], "Paired initial state differs")
                    paired_initial = saved["initial_state_sha256"]
                    all_summaries.append(saved)
                    print(f"TRAIN reuse verified completed {seed}/{variant}/{arm}", flush=True)
                    continue
                if path.exists():
                    raise FileExistsError(f"Incomplete run preserved for review: {path}")
                seed_everything(seed)
                model = c.Scorer(variant)
                initial = c.state_hash(model)
                c.require(paired_initial is None or initial == paired_initial, "Paired model initialization mismatch")
                paired_initial = initial
                model.cuda()
                path.mkdir(parents=True)
                config = {"seed": seed, "variant": variant, "arm": arm, "protocol_sha256": protocol_sha,
                          "parameters": sum(p.numel() for p in model.parameters()), "initial_state_sha256": initial,
                          "training": protocol["training"], "position_dropout": model.position_dropout,
                          "consumed_manifest_sha256": protocol["manifest_sha256"], "labels_sha256": protocol["labels_sha256"]}
                c.write(path / "config.json", config)
                shutil.copy2(c.OUT / "study_manifest.json", path / "study_manifest.json")
                loader = DataLoader([r["graph"] for r in data["train"][arm]], batch_size=16, shuffle=True,
                                    generator=torch.Generator().manual_seed(seed), num_workers=0)
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=0.)
                pos_weight = torch.tensor(protocol["pos_weight"], dtype=torch.float32, device="cuda")
                best, best_epoch = -1., None
                history, order_hashes = [], []
                started = time.monotonic()
                torch.cuda.reset_peak_memory_stats()
                print(f"TRAIN start {seed}/{variant}/{arm} parameters={config['parameters']}", flush=True)
                for epoch in range(1, 11):
                    model.train()
                    weighted_loss, count, order = 0., 0, []
                    for batch in loader:
                        order.extend(batch.study_ordinal.tolist())
                        batch = batch.to("cuda")
                        optimizer.zero_grad(set_to_none=True)
                        logits = model(batch)
                        c.require(torch.isfinite(logits).all(), "Nonfinite training logits")
                        loss = c.adapter.sentence_loss(logits, batch, pos_weight)
                        c.require(torch.isfinite(loss), "Nonfinite training loss")
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                        optimizer.step()
                        n = int(batch.sentence_mask.sum())
                        weighted_loss += loss.item() * n
                        count += n
                    c.require(sorted(order) == list(range(1000)), "Training epoch skipped/repeated documents")
                    order_hashes.append(__import__("hashlib").sha256(json.dumps(order).encode()).hexdigest())
                    logits = infer(model, data["dev"][arm][:500])
                    score = primary_score(data["dev"][arm][:500], logits, cache)
                    history.append({"epoch": epoch, "sentence_bce": weighted_loss/count, "dev_tuning_rouge1_f1": score, "shuffle_sha256": order_hashes[-1]})
                    if score > best:
                        best, best_epoch = score, epoch
                        torch.save({"state_dict": model.state_dict(), "config": config, "epoch": epoch}, path / "best.pt")
                    c.write(path / "history.json", history)
                    print(f"TRAIN {seed}/{variant}/{arm} epoch={epoch}/10 loss={weighted_loss/count:.5f} tuning_R1={100*score:.3f}", flush=True)
                checkpoint = torch.load(path / "best.pt", map_location="cuda", weights_only=True)
                model.load_state_dict(checkpoint["state_dict"], strict=True)
                values = infer(model, data["dev"][arm])
                c.write(path / "best_logits.json", {"ids": [r["id"] for r in data["dev"][arm]], "logits": values})
                summary = dict(config, status="completed", best_epoch=best_epoch, best_tuning_rouge1_f1=best,
                               elapsed_seconds=time.monotonic()-started, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                               checkpoint_sha256=c.sha256(path / "best.pt"), logits_sha256=c.sha256(path / "best_logits.json"),
                               shuffle_hashes=order_hashes, test_evaluated=False)
                c.write(path / "summary.json", summary)
                all_summaries.append(summary)
                c.write(c.OUT / "training_progress.json", all_summaries)
                print(f"TRAIN completed {len(all_summaries)}/30 {seed}/{variant}/{arm}: epoch{best_epoch}, seconds={summary['elapsed_seconds']:.1f}", flush=True)
                del model, optimizer, checkpoint
                torch.cuda.empty_cache()
    c.write(c.OUT / "training_summary.json", all_summaries)


def evaluate():
    protocol, data = load_prepared()
    examples = data["dev"]["original"]
    del data
    destination = c.OUT / "evaluation"
    destination.mkdir(exist_ok=True)
    all_summaries, tuning_rows = [], []
    for seed in c.SEEDS:
        for variant in c.VARIANTS:
            for arm in c.ARMS:
                path = run_path(seed, variant, arm)
                receipt = c.read(path / "summary.json")
                c.verify_file(path / "best.pt", receipt["checkpoint_sha256"])
                c.verify_file(path / "best_logits.json", receipt["logits_sha256"])
                saved = c.read(path / "best_logits.json")
                c.require(saved["ids"] == [r["id"] for r in examples], "Logits ID order mismatch")
                logits = saved["logits"]
                thresholds = {}
                for block in (True, False):
                    for clean in (False, True):
                        value, curve = c.tune_threshold(examples[:500], logits[:500], block, clean)
                        thresholds[f"b{int(block)}_c{int(clean)}"] = value
                        tuning_rows.extend({"seed": seed, "variant": variant, "arm": arm, "block": block, "clean": clean,
                                            "threshold": i/100, "tuning_rouge1_f1": score} for i, score in enumerate(curve))
                prefix = f"s{seed}_{variant}_{arm}"
                array = np.empty((8, 1000, len(c.METRICS)), dtype=np.float64)
                outcomes = {}
                with gzip.open(destination / f"{prefix}.jsonl.gz", "wt", encoding="utf-8") as stream:
                    for cell, (length, block, clean) in enumerate(c.CELLS):
                        threshold = thresholds[f"b{int(block)}_c{int(clean)}"] if length == "threshold" else None
                        for i, (example, values) in enumerate(zip(examples, logits)):
                            indices = c.select(values, example["sentences"], block, threshold)
                            key = i, tuple(indices), clean
                            if key not in outcomes:
                                outcomes[key] = c.metric_vector(example, values, indices, clean)
                            vector, summary = outcomes[key]
                            array[cell, i] = vector
                            stream.write(json.dumps({"id": example["id"], "cell": c.CELL_NAMES[cell], "selected": indices,
                                                     "raw_summary": c.render(example["sentences"], indices), "summary": summary,
                                                     "metrics": {k: float(v) if np.isfinite(v) else None for k, v in zip(c.METRICS, vector)}}, ensure_ascii=False) + "\n")
                        for partition, part in (("tuning", array[cell, :500]), ("exploratory", array[cell, 500:])):
                            means = {name: float(np.nanmean(part[:, j])) for j, name in enumerate(c.METRICS)}
                            frequency = means["lead12_frequency"]
                            means["lead12_precision"] = means["lead12_correct"] / frequency if frequency else None
                            all_summaries.append(dict(seed=seed, variant=variant, arm=arm, cell=c.CELL_NAMES[cell], partition=partition,
                                                      threshold=threshold, **means))
                np.savez_compressed(destination / f"{prefix}.npz", metrics=array)
                c.write(destination / f"{prefix}.json", {"thresholds": thresholds, "checkpoint_sha256": receipt["checkpoint_sha256"],
                                                         "logits_sha256": receipt["logits_sha256"], "metrics": list(c.METRICS), "cells": c.CELL_NAMES,
                                                         "npz_sha256": c.sha256(destination / f"{prefix}.npz"),
                                                         "predictions_sha256": c.sha256(destination / f"{prefix}.jsonl.gz")})
                print(f"EVALUATE completed {seed}/{variant}/{arm}: 8 cells", flush=True)
    c.csv_write(c.OUT / "per_seed_metrics.csv", all_summaries)
    c.csv_write(c.OUT / "threshold_tuning.csv", tuning_rows)
    c.write(c.OUT / "evaluation_complete.json", {"checkpoints": 30, "cells": 240, "documents_per_cell": 1000,
                                                "per_seed_metrics_sha256": c.sha256(c.OUT / "per_seed_metrics.csv"),
                                                "threshold_tuning_sha256": c.sha256(c.OUT / "threshold_tuning.csv")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train", "evaluate"))
    args = parser.parse_args()
    # Bound tiny-graph CPU overhead; consistent across all fresh study runs.
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for protocol-matched study")
    {"prepare": prepare, "train": train, "evaluate": evaluate}[args.stage]()


if __name__ == "__main__":
    main()
