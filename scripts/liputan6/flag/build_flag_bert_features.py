"""Build sentence-context BERT features from complete FLAG word alignments.

All node rows follow the frozen adjacency node map. Unresolved alignments stop
the entire cohort before inference; no document or AMR node is silently dropped.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import tempfile

import numpy as np

import align_flag_amr as aligner
import build_flag_adjacency as graphs

ROOT = graphs.ROOT
MODEL_ID = "google-bert/bert-base-multilingual-cased"
MODEL_DIR = ROOT / "data/models/flag_bert_base_multilingual_cased"
OUTPUT = ROOT / "data/liputan6/flag_experimental_bert_features_top1000_factuality"
WORD_OUTPUT = ROOT / "data/liputan6/flag_experimental_bert_word_features_top1000_factuality"


def download_model(folder):
    from huggingface_hub import HfApi, snapshot_download
    folder.mkdir(parents=True, exist_ok=True)
    revision = HfApi().model_info(MODEL_ID).sha
    snapshot_download(MODEL_ID, revision=revision, local_dir=folder,
                      allow_patterns=["config.json", "model.safetensors", "tokenizer.json",
                                      "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"])
    files = {p.name: graphs.sha256(p) for p in folder.iterdir() if p.is_file() and p.name != "model_receipt.json"}
    if not {"config.json", "model.safetensors", "tokenizer.json", "vocab.txt"} <= set(files):
        raise ValueError("Incomplete BERT model/tokenizer download")
    graphs.write_json(folder / "model_receipt.json", {"model_id": MODEL_ID, "revision": revision,
                                                     "files_sha256": files})
    print(f"Downloaded and fingerprinted {MODEL_ID}@{revision}: {folder}", flush=True)


def assemble_features(mapping, alignment, word_features, hidden_size):
    features = np.zeros((len(mapping["nodes"]), hidden_size), dtype=np.float32)
    records = {r["node_index"]: r for r in alignment["alignments"]}
    for node in mapping["nodes"]:
        if node["type"] in {"document", "sentence"}:
            continue
        record = records[node["index"]]
        if record["status"] == "unresolved" or not record["word_indices"]:
            raise ValueError(f"Unresolved AMR node: {node['id']}")
        vectors = word_features[node["sentence_index"]][record["word_indices"]]
        features[node["index"]] = vectors.mean(axis=0)
    if not np.isfinite(features).all():
        raise ValueError("Non-finite feature matrix")
    return features


def encode_words(sentences, tokenizer, model, device, batch_size, stride):
    """Sum the last 4 layers, then average WordPiece occurrences per source word.

    Overlength sentences use overlapping windows; all subtoken occurrences,
    including overlap, participate in the word average. No source word is lost.
    """
    import torch
    encoded = tokenizer(sentences, is_split_into_words=True, return_overflowing_tokens=True,
                        max_length=model.config.max_position_embeddings, truncation=True,
                        stride=stride, padding=True, return_tensors="pt")
    owners = encoded.pop("overflow_to_sample_mapping").tolist()
    word_ids = [encoded.word_ids(i) for i in range(len(owners))]
    sums = [np.zeros((len(s), model.config.hidden_size), dtype=np.float32) for s in sentences]
    counts = [np.zeros(len(s), dtype=np.int64) for s in sentences]
    with torch.inference_mode():
        for start in range(0, len(owners), batch_size):
            stop = min(start + batch_size, len(owners))
            batch = {key: value[start:stop].to(device) for key, value in encoded.items()}
            result = model(**batch, output_hidden_states=True, return_dict=True)
            values = torch.stack(result.hidden_states[-4:]).sum(dim=0).float().cpu().numpy()
            for offset, chunk in enumerate(range(start, stop)):
                owner = owners[chunk]
                for token_index, word_index in enumerate(word_ids[chunk]):
                    if word_index is not None:
                        sums[owner][word_index] += values[offset, token_index]
                        counts[owner][word_index] += 1
            del result, batch, values
    for sentence, count in enumerate(counts):
        if np.any(count == 0):
            raise ValueError(f"Tokenizer lost source words: sentence {sentence}, indices {np.where(count == 0)[0].tolist()}")
    return [value / count[:, None] for value, count in zip(sums, counts)], len(owners)


def preflight(args):
    report = graphs.read_json(args.graph_root / "build_report.json")
    lock = graphs.read_json(args.graph_root / "lock.json")
    manifest = graphs.read_json(args.graph_root / "split_manifest.json")
    alignment_report = graphs.read_json(args.alignment_root / "alignment_report.json")
    if (graphs.sha256(args.graph_root / "split_manifest.json") != report["manifest_sha256"]
            or graphs.sha256(args.graph_root / "lock.json") != report["lock_sha256"]
            or alignment_report["graph_manifest_sha256"] != report["manifest_sha256"]
            or alignment_report["graph_build_report_sha256"] != graphs.sha256(args.graph_root / "build_report.json")
            or [r["doc_id"] for r in report["documents"]] != manifest["train"]
            or [r["doc_id"] for r in lock["documents"]] != manifest["train"]
            or [r["doc_id"] for r in alignment_report["documents"]] != manifest["train"]):
        raise ValueError("Graph/lock/alignment cohort provenance mismatch")
    failures = []
    for record, locked, aligned in zip(report["documents"], lock["documents"], alignment_report["documents"]):
        mapping, words = aligner.load_document(args.graph_root, record, args.source_root, locked)
        path = args.alignment_root / "train" / f"{record['doc_id']}.alignments.json"
        if graphs.sha256(path) != aligned["sha256"]:
            raise ValueError(f"Alignment checksum mismatch: {record['doc_id']}")
        data = graphs.read_json(path)
        if (data["schema_version"] != aligner.ALIGNMENT_SCHEMA
                or data["node_map_sha256"] != record["node_map_sha256"]
                or data["source_json_sha256"] != locked["source_json_sha256"]):
            raise ValueError(f"Alignment provenance mismatch: {record['doc_id']}")
        unresolved = aligner.validate_document(data, mapping, words)
        if unresolved:
            failures.append({"doc_id": record["doc_id"], "unresolved_nodes": len(unresolved)})
    if failures:
        raise ValueError(f"Feature generation blocked: {sum(r['unresolved_nodes'] for r in failures):,} unresolved AMR nodes "
                         f"across {len(failures):,}/{len(manifest['train']):,} locked documents. "
                         f"See {args.alignment_root / 'alignment_report.json'}. No feature output published.")
    return report, lock, manifest, alignment_report


def load_bert(args):
    import torch
    from transformers import AutoTokenizer, BertModel
    model_receipt = graphs.read_json(args.model_dir / "model_receipt.json")
    for filename, expected in model_receipt["files_sha256"].items():
        if graphs.sha256(args.model_dir / filename) != expected:
            raise ValueError(f"Changed model/tokenizer file: {filename}")
    device = "cuda" if torch.cuda.is_available() and args.device == "auto" else ("cpu" if args.device == "auto" else args.device)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    model = BertModel.from_pretrained(args.model_dir, local_files_only=True, add_pooling_layer=False,
                                      attn_implementation="eager").to(device).eval()
    # Transformers 4.57.6 falsely diagnoses local legacy BERT configs without a
    # transformers_version as Mistral. Keep the original WordPiece tokenizer.
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True,
                                              use_fast=True, fix_mistral_regex=False)
    if not tokenizer.is_fast or model.config.model_type != "bert" or model.config.hidden_size != 768:
        raise ValueError("Expected fast tokenizer and BERT with 768-dimensional hidden states")
    return model, tokenizer, device, model_receipt


def build_words(args):
    """Cache contextual source-word vectors without claiming node alignment."""
    if args.word_feature_output.exists():
        raise FileExistsError(f"Refusing to overwrite word features: {args.word_feature_output}")
    report = graphs.read_json(args.graph_root / "build_report.json")
    lock = graphs.read_json(args.graph_root / "lock.json")
    manifest = graphs.read_json(args.graph_root / "split_manifest.json")
    if (graphs.sha256(args.graph_root / "split_manifest.json") != report["manifest_sha256"]
            or graphs.sha256(args.graph_root / "lock.json") != report["lock_sha256"]
            or [r["doc_id"] for r in report["documents"]] != manifest["train"]
            or [r["doc_id"] for r in lock["documents"]] != manifest["train"]):
        raise ValueError("Locked graph/manifest provenance mismatch")
    model, tokenizer, device, receipt = load_bert(args)
    args.word_feature_output.parent.mkdir(parents=True, exist_ok=True)
    summaries, totals = [], Counter()
    with tempfile.TemporaryDirectory(prefix=".flag-word-features-", dir=args.word_feature_output.parent) as temp:
        stage = Path(temp) / "features"
        (stage / "train").mkdir(parents=True)
        for ordinal, (record, locked) in enumerate(zip(report["documents"], lock["documents"]), 1):
            _, words = aligner.load_document(args.graph_root, record, args.source_root, locked)
            vectors, windows = encode_words(words, tokenizer, model, device, args.batch_size, args.stride)
            path = stage / "train" / f"{record['doc_id']}.npz"
            arrays = {f"sentence_{j:06d}": v.astype(np.float32) for j, v in enumerate(vectors)}
            if any(v.shape != (len(w), 768) or not np.isfinite(v).all() for v, w in zip(arrays.values(), words)):
                raise ValueError(f"Invalid word feature array: {record['doc_id']}")
            np.savez_compressed(path, **arrays)
            with np.load(path, allow_pickle=False) as saved:
                if saved.files != list(arrays) or any(not np.array_equal(saved[k], v) for k, v in arrays.items()):
                    raise ValueError(f"Word feature serialization mismatch: {record['doc_id']}")
            map_path = stage / "train" / f"{record['doc_id']}.words.json"
            graphs.write_json(map_path, {"doc_id": record["doc_id"], "words": words,
                                         "source_json_sha256": locked["source_json_sha256"]})
            summaries.append({"doc_id": record["doc_id"], "sentences": len(words),
                              "words": sum(map(len, words)), "sha256": graphs.sha256(path),
                              "word_map_sha256": graphs.sha256(map_path),
                              "source_json_sha256": locked["source_json_sha256"]})
            totals.update(documents=1, sentences=len(words), words=sum(map(len, words)), sentence_windows=windows)
            if ordinal % 25 == 0:
                print(f"Cached contextual word features {ordinal:,}/{len(manifest['train']):,}", flush=True)
        graphs.write_json(stage / "split_manifest.json", manifest)
        graphs.write_json(stage / "word_feature_report.json", {
            "created_utc": datetime.now(timezone.utc).isoformat(), "totals": dict(totals),
            "scope": "Contextual canonical-word vectors only; not graph-node feature matrices",
            "manifest_sha256": report["manifest_sha256"], "model": receipt,
            "script_sha256": graphs.sha256(__file__), "device": device,
            "pooling": "sum last four BERT layers, mean all WordPiece occurrences per canonical word",
            "max_length": model.config.max_position_embeddings, "stride": args.stride,
            "dtype": "float32", "seed": 0, "deterministic_algorithms": True,
            "python": platform.python_version(),
            "packages": {p: version(p) for p in ("torch", "transformers", "tokenizers", "numpy")},
            "documents": summaries,
        })
        stage.rename(args.word_feature_output)
    print(f"BUILT contextual source-word features for {len(summaries):,} documents: {args.word_feature_output}")


def build(args):
    import torch
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite feature output: {args.output}")
    report, lock, manifest, alignment_report = preflight(args)
    model, tokenizer, device, model_receipt = load_bert(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summaries, totals = [], Counter()
    with tempfile.TemporaryDirectory(prefix=".flag-features-", dir=args.output.parent) as temp:
        stage = Path(temp) / "features"
        (stage / "train").mkdir(parents=True)
        for ordinal, (record, locked) in enumerate(zip(report["documents"], lock["documents"]), 1):
            mapping, words = aligner.load_document(args.graph_root, record, args.source_root, locked)
            alignment_path = args.alignment_root / "train" / f"{record['doc_id']}.alignments.json"
            alignment = graphs.read_json(alignment_path)
            aligner.validate_document(alignment, mapping, words, require_complete=True)
            vectors, windows = encode_words(words, tokenizer, model, device, args.batch_size, args.stride)
            features = assemble_features(mapping, alignment, vectors, model.config.hidden_size)
            path = stage / "train" / f"{record['doc_id']}.npy"
            np.save(path, features, allow_pickle=False)
            restored = np.load(path, allow_pickle=False)
            if not np.array_equal(restored, features):
                raise ValueError(f"Feature serialization mismatch: {record['doc_id']}")
            summaries.append({"doc_id": record["doc_id"], "shape": list(features.shape),
                              "sha256": graphs.sha256(path), "node_map_sha256": record["node_map_sha256"],
                              "alignment_sha256": graphs.sha256(alignment_path)})
            totals.update(documents=1, nodes=features.shape[0], sentence_windows=windows)
            if ordinal % 25 == 0:
                print(f"Built {ordinal:,}/{len(manifest['train']):,} feature matrices", flush=True)
        graphs.write_json(stage / "split_manifest.json", manifest)
        graphs.write_json(stage / "feature_report.json", {
            "created_utc": datetime.now(timezone.utc).isoformat(), "totals": dict(totals),
            "manifest_sha256": report["manifest_sha256"],
            "alignment_report_sha256": graphs.sha256(args.alignment_root / "alignment_report.json"),
            "script_sha256": graphs.sha256(__file__), "model": model_receipt,
            "pooling": "sum last four BERT hidden layers; average all WordPiece occurrences per canonical word; mean aligned words per AMR node",
            "long_sentences": {"max_length": model.config.max_position_embeddings, "stride": args.stride,
                               "overlap_policy": "average all occurrences; no truncation loss"},
            "virtual_nodes": "exact float32 zero vectors", "dtype": "float32", "hidden_size": 768,
            "seed": 0, "deterministic_algorithms": True, "device": device,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
            "python": platform.python_version(), "packages": {p: version(p) for p in ("torch", "transformers", "numpy", "tokenizers", "Sastrawi")},
            "documents": summaries,
        })
        stage.rename(args.output)
    print(f"BUILT {len(summaries):,} BERT node-feature matrices: {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-model", action="store_true", help="Download pinned multilingual BERT and stop")
    parser.add_argument("--preflight-only", action="store_true", help="Validate all alignments without inference")
    parser.add_argument("--word-features-only", action="store_true", help="Cache source-word BERT vectors; does not create graph-node matrices")
    parser.add_argument("--word-feature-output", type=Path, default=WORD_OUTPUT)
    parser.add_argument("--graph-root", type=Path, default=graphs.OUTPUT)
    parser.add_argument("--source-root", type=Path, default=graphs.SOURCE)
    parser.add_argument("--alignment-root", type=Path, default=aligner.DEFAULT_OUTPUT)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if args.batch_size < 1 or not 0 <= args.stride < 510:
        parser.error("Require positive batch size and 0 <= stride < 510")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if sum([args.download_model, args.preflight_only, args.word_features_only]) > 1:
        parser.error("Choose at most one of --download-model, --preflight-only, --word-features-only")
    if args.download_model:
        download_model(args.model_dir)
    elif args.preflight_only:
        preflight(args)
        print("All locked node alignments passed preflight")
    elif args.word_features_only:
        build_words(args)
    else:
        build(args)


if __name__ == "__main__":
    main()
