"""Freeze train1000/dev500 and prepare original-vs-FLAG E024 comparison inputs."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy import sparse
import torch

import align_flag_amr as aligner
import build_flag_adjacency as graphs
import build_flag_bert_features as bert
import build_flag_hybrid_bert_features as hybrid
import refine_flag_alignments as refine

ROOT = graphs.ROOT
LOCK = ROOT / "datasets/locks/flag_e024_comparison_train1000_dev500"
OUTPUT = ROOT / "data/liputan6/flag_e024_comparison_train1000_dev500"
ORIGINAL = ROOT / "datasets/bundles/liputan6_full_116663"


def create_or_verify_lock(args):
    pilot = graphs.read_json(graphs.DEFAULT_LOCK / "split_manifest.json")
    full = graphs.read_json(graphs.PARENT_LOCK / "split_manifest.json")
    manifest = {"train": pilot["train"], "dev": full["dev"][:500], "test": full["test"]}
    if len(manifest["train"]) != 1000 or len(manifest["dev"]) != 500:
        raise ValueError("Expected train1000/dev500")
    if args.lock_dir.exists():
        receipt = graphs.read_json(args.lock_dir / "lock.json")
        if (graphs.read_json(args.lock_dir / "split_manifest.json") != manifest
                or graphs.sha256(args.lock_dir / "split_manifest.json") != receipt["manifest_sha256"]):
            raise ValueError("Comparison cohort lock changed")
        return manifest, receipt
    db = graphs.connect(args.dev_database)
    records = []
    try:
        for doc in manifest["dev"]:
            _, record = graphs.document_inputs(db, args.source_root, doc, split="dev")
            records.append(dict(record, split="dev"))
    finally:
        db.close()
    args.lock_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".flag-comparison-lock-", dir=args.lock_dir.parent) as temp:
        stage = Path(temp) / "lock"
        stage.mkdir()
        graphs.write_json(stage / "split_manifest.json", manifest)
        receipt = {"schema_version": "flag-e024-comparison-lock-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
                   "selection": "train: existing locked factuality top1000; dev: first500 in authoritative full-lock dev order; test membership retained but unused",
                   "train_documents": 1000, "dev_documents": 500, "test_evaluated": False,
                   "manifest_sha256": graphs.sha256(stage / "split_manifest.json"),
                   "parent_pilot_manifest_sha256": graphs.sha256(graphs.DEFAULT_LOCK / "split_manifest.json"),
                   "parent_full_manifest_sha256": graphs.sha256(graphs.PARENT_LOCK / "split_manifest.json"),
                   "dev_inputs": records}
        graphs.write_json(stage / "lock.json", receipt)
        stage.rename(args.lock_dir)
    return manifest, receipt


def original_subset(args, manifest, stage):
    report = graphs.read_json(args.original_bundle / "bundle_manifest.json")
    consumed, counts = [], {}
    for split in ("train", "dev"):
        selected, wanted = {}, set(manifest[split])
        for part in report["parts"]:
            if part["split"] != split:
                continue
            path = args.original_bundle / part["name"]
            if graphs.sha256(path) != part["sha256"]:
                raise ValueError(f"Original E024 input checksum mismatch: {path}")
            rows = torch.load(path, map_location="cpu", weights_only=True)
            for row in rows:
                doc = str(row["id"])
                if doc not in wanted:
                    continue
                if doc in selected:
                    raise ValueError(f"Duplicate original feature ID: {split}/{doc}")
                source = graphs.read_json(args.source_root / split / f"{doc}.json")
                sentences = [" ".join(w) for w in source["clean_article"]]
                reference = " ".join(" ".join(w) for w in source["clean_summary"])
                if row["sentences"] != sentences or row["reference"] != reference:
                    raise ValueError(f"Original/canonical text mismatch: {split}/{doc}")
                if row["embeddings"].shape != (len(sentences), 768) or row["adjacency"].shape != (len(sentences), len(sentences)):
                    raise ValueError(f"Original sentence matrix dimensions: {doc}")
                # Clone selected tensors so no full-shard storage is retained.
                selected[doc] = {"id": doc, "embeddings": row["embeddings"].clone(),
                                 "adjacency": row["adjacency"].clone(), "gold": row["gold"],
                                 "sentences": sentences, "reference": reference,
                                 "oracle_signature": row["oracle_signature"]}
            consumed.append({"split": split, "name": part["name"], "sha256": part["sha256"]})
            del rows
            if set(selected) == wanted:
                break
        if set(selected) != wanted:
            raise ValueError(f"Missing original {split} features: {sorted(wanted-set(selected))[:10]}")
        ordered = [selected[doc] for doc in manifest[split]]
        torch.save(ordered, stage / f"original_{split}.pt")
        counts[split] = len(ordered)
        print(f"Frozen original inputs: {split}={len(ordered)}", flush=True)
    return consumed, counts


def build_dev(args, manifest, lock, stage, model_resources=None):
    model, tokenizer, device, receipt = model_resources if model_resources is not None else bert.load_bert(args)
    parent = graphs.read_json(args.train_bundle / "bundle_manifest.json")
    if parent["model"] != receipt:
        raise ValueError("Dev BERT differs from training BERT")
    with np.load(args.train_bundle / "fallback_label_embeddings.npz", allow_pickle=False) as cache:
        label_vectors = {str(label): value.copy() for label, value in zip(cache["labels"], cache["embeddings"])}
    prepared, labels = [], set()
    db = graphs.connect(args.dev_database)
    try:
        for ordinal, (doc, locked) in enumerate(zip(manifest["dev"], lock["dev_inputs"]), 1):
            parsed, actual = graphs.document_inputs(db, args.source_root, doc, split="dev")
            if actual != {k: v for k, v in locked.items() if k != "split"}:
                raise ValueError(f"Dev inputs changed since lock creation: {doc}")
            _, mapping = graphs.build_graph(parsed, doc)
            words = graphs.read_json(args.source_root / "dev" / f"{doc}.json")["clean_article"]
            records = []
            for j, sentence in enumerate(words):
                nodes = [n for n in mapping["nodes"] if n.get("sentence_index") == j and n["type"].startswith("amr_")]
                edges = [e for e in mapping["amr_edges"] if e["sentence_index"] == j]
                records.extend(aligner.align_sentence(nodes, edges, j, sentence))
            alignment = {"doc_id": doc, "words": words, "alignments": records}
            refine.refine_document(alignment, mapping)
            aligner.validate_document(alignment, mapping, words)
            adjacency, filtered = hybrid.remove_wiki(mapping)
            by_index = {r["node_index"]: r for r in records}
            labels.update(hybrid.processed_label(n) for n in filtered["nodes"]
                          if n["type"].startswith("amr_") and by_index[n["source_node_index"]]["status"] == "unresolved")
            vectors, _ = bert.encode_words(words, tokenizer, model, device, 4, args.stride)
            prepared.append((doc, adjacency, filtered, alignment, vectors))
            if ordinal % 25 == 0:
                print(f"Prepared dev AMR alignment and BERT context {ordinal}/{len(manifest['dev'])}", flush=True)
    finally:
        db.close()
    unseen = sorted(labels-set(label_vectors))
    for start in range(0, len(unseen), 128):
        chunk = unseen[start:start+128]
        vectors, _ = bert.encode_words([text.split() for text in chunk], tokenizer, model, device, 32, args.stride)
        label_vectors.update({text: value.mean(axis=0).astype(np.float32) for text, value in zip(chunk, vectors)})
    (stage / "dev").mkdir()
    documents, totals = [], Counter()
    for doc, adjacency, mapping, alignment, vectors in prepared:
        features, sources = hybrid.assemble(mapping, alignment, vectors, label_vectors)
        paths = {"adjacency": stage / "dev" / f"{doc}.adjacency.npz",
                 "features": stage / "dev" / f"{doc}.features.npy",
                 "nodes": stage / "dev" / f"{doc}.nodes.json",
                 "feature_sources": stage / "dev" / f"{doc}.feature_sources.json"}
        sparse.save_npz(paths["adjacency"], adjacency)
        np.save(paths["features"], features, allow_pickle=False)
        graphs.write_json(paths["nodes"], mapping)
        graphs.write_json(paths["feature_sources"], {"doc_id": doc, "nodes": sources})
        counts = Counter(r["feature_source"] for r in sources)
        totals.update(counts)
        totals.update(documents=1, nodes=len(mapping["nodes"]), sentences=mapping["sentence_count"])
        documents.append({"doc_id": doc, "split": "dev", "nodes": len(mapping["nodes"]),
                          "feature_sources": dict(counts), "files_sha256": {key: graphs.sha256(path) for key, path in paths.items()}})
    used_labels = sorted(labels)
    np.savez_compressed(stage / "dev_fallback_labels.npz", labels=np.array(used_labels, dtype=str),
                        embeddings=np.stack([label_vectors[text] for text in used_labels]))
    return documents, dict(totals), receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock-dir", type=Path, default=LOCK)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--source-root", type=Path, default=graphs.SOURCE)
    parser.add_argument("--dev-database", type=Path, default=graphs.DATABASE.with_name("dev.sqlite"))
    parser.add_argument("--original-bundle", type=Path, default=ORIGINAL)
    parser.add_argument("--train-bundle", type=Path, default=hybrid.OUTPUT)
    parser.add_argument("--model-dir", type=Path, default=bert.MODEL_DIR)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--stride", type=int, default=64)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Existing comparison inputs preserved: {args.output}")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    manifest, lock = create_or_verify_lock(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".flag-e024-comparison-", dir=args.output.parent) as temp:
        stage = Path(temp) / "comparison"
        stage.mkdir()
        consumed, counts = original_subset(args, manifest, stage)
        documents, totals, model = build_dev(args, manifest, lock, stage)
        graphs.write_json(stage / "split_manifest.json", manifest)
        graphs.write_json(stage / "lock.json", lock)
        graphs.write_json(stage / "comparison_inputs.json", {
            "schema_version": "flag-e024-paired-inputs-v1", "train_documents": 1000, "dev_documents": 500,
            "manifest_sha256": graphs.sha256(stage / "split_manifest.json"),
            "lock_sha256": graphs.sha256(stage / "lock.json"),
            "train_bundle": str(args.train_bundle.resolve()),
            "train_bundle_manifest_sha256": graphs.sha256(args.train_bundle / "bundle_manifest.json"),
            "original_bundle_manifest_sha256": graphs.sha256(args.original_bundle / "bundle_manifest.json"),
            "original_parts_consumed": consumed, "original_counts": counts, "dev_totals": totals,
            "model": model, "feature_policy": hybrid.FEATURE_POLICY,
            "files_sha256": {name: graphs.sha256(stage / name) for name in ("original_train.pt", "original_dev.pt", "dev_fallback_labels.npz")},
            "script_sha256": graphs.sha256(__file__), "documents": documents,
            "helper_scripts_sha256": {Path(m.__file__).name: graphs.sha256(m.__file__) for m in (graphs, aligner, refine, hybrid, bert)},
            "created_utc": datetime.now(timezone.utc).isoformat(), "test_evaluated": False})
        stage.rename(args.output)
    print(f"PAIRED COMPARISON INPUTS READY: {args.output}", flush=True)


if __name__ == "__main__":
    main()
