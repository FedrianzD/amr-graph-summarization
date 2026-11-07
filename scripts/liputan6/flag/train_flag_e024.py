"""Train E024's sentence scorer on the locked no-wiki FLAG node graphs.

Training-only pilot requires an explicit flag because the bundle has no dev
graphs. Supervision and class weights use sentence nodes only.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
from datetime import datetime, timezone
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
from scipy import sparse
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/liputan6
import project_layout  # noqa: E402
project_layout.add_script_dirs()

import build_flag_adjacency as files
from build_full_cohort_bundle import oracle
from project_layout import run_file  # noqa: E402

ROOT = files.ROOT
BUNDLE = ROOT / "data/liputan6/flag_experimental_no_wiki_hybrid_bert_top1000_factuality"
REFERENCE = ROOT / "experiments/E024/runs/smatch-s42"
OUTPUT = ROOT / "experiments/E024/runs/flag-training-only-s42"
ORACLE_CACHE = ROOT / "experiments/archive/E007/runs/s42/inputs/oracle_cache/train"


def atomic_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def reference_functions(reference):
    """Load only the exact registered model and positional function via AST."""
    notebook = files.read_json(run_file(reference, "train_gcn.source.ipynb"))
    cells = {c["id"]: "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"}
    pieces = []
    for cell, name in (("model-evaluation", "SentenceScorer"), ("data-helpers", "make_position_encoding")):
        tree = ast.parse(cells[cell])
        matches = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == name]
        if len(matches) != 1:
            raise ValueError(f"Missing/duplicate E024 definition: {name}")
        pieces.append(ast.get_source_segment(cells[cell], matches[0]))
    source = "\n\n".join(pieces) + "\n"
    scope = {"torch": torch, "nn": nn, "F": F, "math": math, "GCNConv": GCNConv,
             "ARCHITECTURES": {"layernorm": "residual-gcn-concat-layernorm-v1"}}
    exec(compile(source, "frozen_e024_model.py", "exec"), scope)
    return scope["SentenceScorer"], scope["make_position_encoding"], source


def make_graph(raw, adjacency, mapping, gold, position_function):
    n = len(mapping["nodes"])
    sentence_nodes = sorted((node for node in mapping["nodes"] if node["type"] == "sentence"),
                            key=lambda node: node["sentence_index"])
    m = mapping["sentence_count"]
    if (raw.shape != (n, 768) or adjacency.shape != (n, n)
            or len(sentence_nodes) != m
            or [node["sentence_index"] for node in sentence_nodes] != list(range(m))):
        raise ValueError("Graph/sentence dimensions mismatch")
    if gold != sorted(set(gold)) or any(type(j) is not int or not 0 <= j < m for j in gold):
        raise ValueError("Invalid sentence oracle indices")
    sentence_indices = [node["index"] for node in sentence_nodes]
    positions = torch.zeros((n, 16), dtype=torch.float32)
    positions[sentence_indices] = position_function(m, 16)
    mask = torch.zeros(n, dtype=torch.bool)
    mask[sentence_indices] = True
    labels = torch.zeros(n, dtype=torch.float32)
    labels[[sentence_indices[j] for j in gold]] = 1.0
    coo = adjacency.tocoo()
    return Data(x=torch.cat([torch.from_numpy(raw.copy()).float(), positions], dim=-1),
                edge_index=torch.from_numpy(np.stack([coo.row, coo.col]).astype(np.int64)),
                edge_weight=torch.from_numpy(coo.data.astype(np.float32)),
                y=labels, sentence_mask=mask)


def sentence_loss(logits, data, pos_weight):
    return F.binary_cross_entropy_with_logits(logits[data.sentence_mask], data.y[data.sentence_mask],
                                               pos_weight=pos_weight)


def prepare(args, parent_config, position_function):
    report = files.read_json(args.bundle / "bundle_manifest.json")
    manifest = files.read_json(args.bundle / "split_manifest.json")
    lock = files.read_json(args.bundle / "cohort_lock.json")
    authoritative = files.read_json(files.DEFAULT_LOCK / "split_manifest.json")
    if manifest != authoritative or files.sha256(args.bundle / "split_manifest.json") != report["consumed_manifest_sha256"]:
        raise ValueError("Pilot manifest differs from its authoritative experimental lock")
    if (files.sha256(args.bundle / "cohort_lock.json") != report["consumed_lock_sha256"]
            or [r["doc_id"] for r in report["documents"]] != manifest["train"]
            or [r["doc_id"] for r in lock["documents"]] != manifest["train"]):
        raise ValueError("Pilot cohort/order/lock mismatch")
    settings = parent_config["oracle"]
    if version("rouge-score") != settings["rouge_score_version"]:
        raise ValueError("ROUGE package version differs from the E024 oracle")
    examples, label_records, positives, negatives = [], [], 0, 0
    for ordinal, (record, locked) in enumerate(zip(report["documents"], lock["documents"]), 1):
        doc = record["doc_id"]
        paths = {"adjacency": args.bundle / "train" / f"{doc}.adjacency.npz",
                 "features": args.bundle / "train" / f"{doc}.features.npy",
                 "nodes": args.bundle / "train" / f"{doc}.nodes.json",
                 "feature_sources": args.bundle / "train" / f"{doc}.feature_sources.json"}
        for kind, path in paths.items():
            if files.sha256(path) != record["files_sha256"][kind]:
                raise ValueError(f"Changed required training input: {path}")
        source_path = args.source_root / "train" / f"{doc}.json"
        if files.sha256(source_path) != locked["source_json_sha256"]:
            raise ValueError(f"Canonical article changed: {doc}")
        source = files.read_json(source_path)
        sentences = [" ".join(words) for words in source["clean_article"]]
        reference = " ".join(" ".join(words) for words in source["clean_summary"])
        signature = hashlib.sha256(json.dumps({"sentences": sentences, "reference": reference, "settings": settings},
                                               ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        cache_path = args.oracle_cache / f"{doc}.json"
        if cache_path.exists():
            cache = files.read_json(cache_path)
            if cache.get("signature") != signature or cache.get("settings") != settings:
                raise ValueError(f"Existing oracle cache does not match source/settings: {doc}")
            gold = cache["indices"]
        else:
            _, gold = oracle((doc, sentences, reference, settings))
        if len(gold) > settings["max_sentences"]:
            raise ValueError("Oracle sentence budget exceeded")
        mapping = files.read_json(paths["nodes"])
        raw = np.load(paths["features"], allow_pickle=False)
        adjacency = sparse.load_npz(paths["adjacency"])
        if not np.isfinite(raw).all() or not np.all(adjacency.data == 1) or (adjacency != adjacency.T).nnz:
            raise ValueError(f"Invalid graph/features: {doc}")
        if mapping["sentence_count"] != len(sentences) or mapping["doc_id"] != doc:
            raise ValueError(f"Canonical sentence/node mapping mismatch: {doc}")
        graph = make_graph(raw, adjacency, mapping, gold, position_function)
        positives += len(gold)
        negatives += len(sentences) - len(gold)
        label_records.append({"doc_id": doc, "gold_sentence_indices": gold, "signature": signature})
        examples.append(graph)
        if ordinal % 100 == 0:
            print(f"Verified training graph/feature/labels {ordinal:,}/{len(manifest['train']):,}", flush=True)
    if not positives or not negatives:
        raise ValueError("Both sentence label classes are required")
    return examples, label_records, positives, negatives, manifest, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-only", action="store_true", help="Explicitly run without dev evaluation; save final epoch, not best-dev")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    parser.add_argument("--reference-run", type=Path, default=REFERENCE)
    parser.add_argument("--source-root", type=Path, default=files.SOURCE)
    parser.add_argument("--oracle-cache", type=Path, default=ORACLE_CACHE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if not args.training_only and not args.prepare_only:
        parser.error("Matching dev graphs are absent. Choose --training-only explicitly, or prepare a matched dev bundle first.")
    if args.output.exists():
        raise FileExistsError(f"Existing run preserved: {args.output}")
    if not torch.cuda.is_available():
        raise RuntimeError("E024 pilot requires the project GPU")
    args.output.mkdir(parents=True)
    log = (args.output / "training.log").open("w", encoding="utf-8")

    class Tee:
        def __init__(self, stream):
            self.stream = stream
        def write(self, text):
            self.stream.write(text)
            log.write(text)
            log.flush()
        def flush(self):
            self.stream.flush()
            log.flush()

    sys.stdout, sys.stderr = Tee(sys.stdout), Tee(sys.stderr)
    started = time.monotonic()
    try:
        parent = files.read_json(run_file(args.reference_run, "config.json"))
        if parent["execution"]["experiment"] != "E024" or files.read_json(run_file(args.reference_run, "training_summary.json"))["status"] != "completed":
            raise ValueError("Expected completed E024 reference")
        model_class, position_function, frozen_source = reference_functions(args.reference_run)
        train, labels, positives, negatives, manifest, report = prepare(args, parent, position_function)
        config = copy.deepcopy(parent)
        config.update(train_documents=len(train), features={"train": str(args.bundle)},
                      training_selection="frozen experimental top1000 factuality within full-cohort lock",
                      graph_policy=report["graph_policy"], feature_policy=report["feature_policy"],
                      checkpoint_metric=None, source_root=str(args.source_root), adjacency_root=str(args.bundle),
                      split_manifest_sha256=report["consumed_manifest_sha256"], score_column="prob_yes_factuality",
                      feature_sentence_order="verified graph node indices and sentence-only supervision",
                      factuality_csv="cohort selected by the preserved experimental lock")
        config["position_encoding"].update(scope="sentence nodes only; document/AMR positional channels zero")
        config["training"].update(effective_pos_weight=negatives / positives, positive_labels=positives, negative_labels=negatives)
        config["execution"] = {"experiment": "E024_FLAG_TRAIN_ONLY_PILOT", "reference": "E024",
                               "platform": "local", "test_evaluated": False, "dev_evaluated": False,
                               "initialization": "from scratch; no E024 weights loaded",
                               "checkpoint_policy": "last.pt each epoch; renamed final.pt after completion; no best-dev selection",
                               "supervision": "virtual sentence nodes only; document/AMR excluded from loss and class weights",
                               "runner_sha256": files.sha256(__file__), "reference_config_sha256": files.sha256(run_file(args.reference_run, "config.json")),
                               "reference_notebook_sha256": files.sha256(run_file(args.reference_run, "train_gcn.source.ipynb")),
                               "bundle_manifest_sha256": files.sha256(args.bundle / "bundle_manifest.json")}
        config["packages"] = {p: version(p) for p in ("torch", "torch-geometric", "numpy", "scipy", "rouge-score")}
        atomic_json(args.output / "config.json", config)
        atomic_json(args.output / "split_manifest.json", manifest)
        atomic_json(args.output / "cohort_lock.json", files.read_json(args.bundle / "cohort_lock.json"))
        atomic_json(args.output / "bundle_manifest.json", report)
        atomic_json(args.output / "sentence_labels.json", {"settings": parent["oracle"], "documents": labels})
        (args.output / "train_flag_e024.source.py").write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")
        (args.output / "frozen_e024_model.py").write_text(frozen_source, encoding="utf-8")
        if args.prepare_only:
            atomic_json(args.output / "training_summary.json", {"status": "prepared", "training_started": False, "documents": len(train)})
            print("PREPARATION COMPLETED; training not started", flush=True)
            return
        seed = config["training"]["seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        model = model_class(**config["model"], variant="layernorm").to("cuda")
        parameters = sum(p.numel() for p in model.parameters())
        if parameters != files.read_json(run_file(args.reference_run, "model_parameters.json"))["parameters"]:
            raise ValueError("E024 model parameter count drift")
        optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["lr"], weight_decay=config["training"]["weight_decay"])
        loader = DataLoader(train, batch_size=config["training"]["batch_size"], shuffle=True,
                            generator=torch.Generator().manual_seed(seed), num_workers=0)
        pos_weight = torch.tensor(negatives / positives, device="cuda", dtype=torch.float32)
        history = []
        atomic_json(args.output / "training_summary.json", {"status": "running", "experiment": config["execution"]["experiment"],
                    "documents": len(train), "epochs_completed": 0, "dev_evaluated": False, "test_evaluated": False})
        print(f"TRAINING STARTED: documents={len(train)}, sentences={positives+negatives}, parameters={parameters}, "
              f"GPU={torch.cuda.get_device_name(0)}, pos_weight={negatives/positives:.6f}", flush=True)
        torch.cuda.reset_peak_memory_stats()
        for epoch in range(1, config["training"]["epochs"] + 1):
            model.train()
            total_loss = total_sentences = 0
            for number, batch in enumerate(loader, 1):
                batch = batch.to("cuda")
                optimizer.zero_grad(set_to_none=True)
                logits = model(batch)
                loss = sentence_loss(logits, batch, pos_weight)
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite sentence loss")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), config["training"]["gradient_clip"], error_if_nonfinite=True)
                optimizer.step()
                count = int(batch.sentence_mask.sum())
                total_loss += loss.item() * count
                total_sentences += count
                if number == 1 or number % 20 == 0 or number == len(loader):
                    print(f"TRAIN epoch={epoch}/{config['training']['epochs']} batch={number}/{len(loader)} "
                          f"sentence_loss={total_loss/total_sentences:.6f}", flush=True)
            history.append({"epoch": epoch, "train_sentence_loss": total_loss / total_sentences,
                            "supervised_sentences": total_sentences, "elapsed_seconds": time.monotonic() - started})
            atomic_json(args.output / "history.json", history)
            temporary = args.output / "checkpoint.tmp"
            torch.save({"state_dict": model.state_dict(), "config": config, "epoch": epoch,
                        "optimizer_state_dict": optimizer.state_dict(), "training_metrics": history[-1]}, temporary)
            os.replace(temporary, args.output / "last.pt")
            atomic_json(args.output / "training_summary.json", {"status": "running", "epochs_completed": epoch,
                        "documents": len(train), "dev_evaluated": False, "test_evaluated": False})
        os.replace(args.output / "last.pt", args.output / "final.pt")
        atomic_json(args.output / "training_summary.json", {
            "status": "completed", "experiment": config["execution"]["experiment"], "epochs": len(history),
            "documents": len(train), "supervised_sentences": positives + negatives,
            "final_train_sentence_loss": history[-1]["train_sentence_loss"], "parameters": parameters,
            "dev_evaluated": False, "test_evaluated": False, "checkpoint": "final.pt",
            "elapsed_seconds": time.monotonic() - started, "device_name": torch.cuda.get_device_name(0),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "completed_utc": datetime.now(timezone.utc).isoformat()})
        print("E024 FLAG TRAINING-ONLY PILOT COMPLETED", flush=True)
        sys.stdout, sys.stderr = sys.stdout.stream, sys.stderr.stream
        log.close()
        project_layout.organize_run(args.output)  # sort files into checkpoint/, metrics/, ...
    except Exception as error:
        atomic_json(args.output / "training_summary.json", {"status": "failed", "error": repr(error)})
        raise


if __name__ == "__main__":
    main()
