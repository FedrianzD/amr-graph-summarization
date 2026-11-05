"""Frozen scientific protocol, model variants and decoding for the LEAD pilot."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
from rouge_score import rouge_scorer
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GCNConv

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/liputan6"))
sys.path.insert(0, str(ROOT / "codex/audits"))
import train_flag_e024 as adapter
import run_flag_e024_comparison as paired
import export_flag_validation_predictions as exporter
import audit_lead_bias_decoding as previous

SEEDS = (42, 43, 44)
ARMS = ("original", "hybrid")
VARIANTS = ("early", "none", "late", "drop30", "drop50")
OUT = ROOT / "artifacts/studies/LEAD-bias-pilot3seeds"
RUNS = ROOT / "runs/studies/LEAD-bias-pilot3seeds"
PREFIX = re.compile(r"^\s*Liputan6\s*\.\s*com\s*,\s*Jakarta\s*:\s*", re.IGNORECASE)
# Priority order is predeclared: primary decoder first, then stable product order.
CELLS = [(length, block, clean) for length in ("top2", "threshold") for block in (True, False) for clean in (False, True)]
CELL_NAMES = [f"{length}_b{int(block)}_c{int(clean)}" for length, block, clean in CELLS]
ROUGE_NAMES = ("rouge1", "rouge2", "rougeL")
METRICS = tuple(f"{name}_{part}" for name in ROUGE_NAMES for part in ("precision", "recall", "f1")) + (
    "sentence_precision", "sentence_recall", "sentence_f1", "exact_set_accuracy", "sentence_count",
    "lead12_frequency", "lead12_correct", "mean_gold_rank", "nonlead_gold_recall", "cleaner_changed")
SCORER = rouge_scorer.RougeScorer(list(ROUGE_NAMES), use_stemmer=False)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_file(path, expected):
    require(sha256(path) == expected, f"Input checksum mismatch: {path}")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def csv_write(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class Scorer(nn.Module):
    def __init__(self, variant):
        super().__init__()
        require(variant in VARIANTS, "Unknown study variant")
        self.variant = variant
        self.position_dropout = {"drop30": .3, "drop50": .5}.get(variant, 0.)
        width = 784 if variant in ("early", "drop30", "drop50") else 768
        self.conv1 = GCNConv(width, 256, cached=False, add_self_loops=True, normalize=True)
        self.conv2 = GCNConv(256, 256, cached=False, add_self_loops=True, normalize=True)
        self.skip = nn.Linear(width, 256, bias=False)
        self.head = nn.Sequential(nn.Linear(528 if variant == "late" else 512, 128), nn.ReLU(), nn.Linear(128, 1))
        self.norm1 = nn.LayerNorm(256, eps=1e-5)
        self.norm2 = nn.LayerNorm(256, eps=1e-5)

    def prepare_features(self, data):
        require(data.x.ndim == 2 and data.x.shape[1] == 784, "Expected frozen raw768+position16 graph")
        raw, position = data.x[:, :768], data.x[:, 768:]
        if self.training and self.position_dropout:
            membership = getattr(data, "batch", None)
            if membership is None:
                membership = torch.zeros(len(raw), dtype=torch.long, device=raw.device)
            count = int(membership.max()) + 1
            keep = (torch.rand(count, device=raw.device) >= self.position_dropout).to(raw.dtype)
            position = position * keep[membership, None]
        x = torch.cat([raw, position], 1) if self.variant in ("early", "drop30", "drop50") else raw
        return x, position

    def forward(self, data):
        x, position = self.prepare_features(data)
        h1 = F.relu(self.norm1(self.conv1(x, data.edge_index, edge_weight=data.edge_weight)))
        h1 = F.dropout(h1, p=.3, training=self.training)
        h2 = self.norm2(self.conv2(h1, data.edge_index, edge_weight=data.edge_weight) + self.skip(x))
        h2 = F.dropout(h2, p=.3, training=self.training)
        z = torch.cat([h1, h2], 1)
        if self.variant == "late":
            z = torch.cat([z, position], 1)
        return self.head(z).squeeze(-1)


def clean_sentence(text, source_index):
    if source_index != 0:
        return text
    stripped = PREFIX.sub("", text, count=1)
    return stripped if stripped.strip() else text


def render(sentences, indices, clean=False):
    return " ".join(clean_sentence(sentences[i], i) if clean else sentences[i] for i in indices)


def select(logits, sentences, block=True, threshold=None):
    require(len(logits) == len(sentences) > 0 and all(math.isfinite(v) for v in logits), "Invalid sentence logits")
    if threshold is not None:
        require(0 <= threshold <= 1, "Invalid threshold")
    ranked = sorted(range(len(logits)), key=lambda i: (-logits[i], i))
    chosen, used = [], set()
    for i in ranked:
        words = sentences[i].lower().split()
        trigrams = set(zip(words, words[1:], words[2:]))
        if block and used.intersection(trigrams):
            continue
        # Highest-scoring sentence is unconditional. Threshold never affects the
        # blocking decision: all later candidates have no higher score.
        if chosen and threshold is not None and sigmoid(logits[i]) < threshold:
            continue
        chosen.append(i)
        used.update(trigrams)
        if len(chosen) == 2:
            break
    return sorted(chosen)


def sigmoid(value):
    return 1 / (1 + math.exp(-value)) if value >= 0 else math.exp(value) / (1 + math.exp(value))


def threshold_from_means(means):
    return max(range(len(means)), key=means.__getitem__) / 100


def tune_threshold(examples, logits, block, clean):
    totals = np.zeros(101, dtype=float)
    grid = np.arange(101) / 100
    for example, values in zip(examples, logits):
        sentences = example["sentences"]
        full = select(values, sentences, block)
        first = min(range(len(values)), key=lambda i: (-values[i], i))
        full_score = SCORER.score(example["reference"], render(sentences, full, clean))["rouge1"].fmeasure
        single_score = SCORER.score(example["reference"], render(sentences, [first], clean))["rouge1"].fmeasure
        second = next((i for i in full if i != first), None)
        totals += np.where(grid <= sigmoid(values[second]), full_score, single_score) if second is not None else single_score
    means = totals / len(examples)
    return threshold_from_means(means), means.tolist()


def metric_vector(example, logits, indices, clean):
    sentences, gold = example["sentences"], set(example["gold"])
    summary = render(sentences, indices, clean)
    raw = render(sentences, indices, False)
    scores = SCORER.score(example["reference"], summary)
    result = [value for name in ROUGE_NAMES for value in (scores[name].precision, scores[name].recall, scores[name].fmeasure)]
    predicted = set(indices)
    hits = len(predicted & gold)
    precision = hits / len(predicted)
    recall = hits / len(gold) if gold else 0.
    f1 = 2 * hits / (len(predicted) + len(gold))
    ranked = sorted(range(len(logits)), key=lambda i: (-logits[i], i))
    ranks = {i: n + 1 for n, i in enumerate(ranked)}
    later = gold - {0, 1}
    result += [precision, recall, f1, float(predicted == gold), len(predicted), float(predicted == {0, 1}),
               float(predicted == gold == {0, 1}), sum(ranks[i] for i in gold) / len(gold) if gold else np.nan,
               len(predicted & later) / len(later) if later else np.nan, float(summary != raw)]
    return np.array(result, dtype=float), summary


def paired_seed_interval(seed_differences, replicates=2000):
    values = np.asarray(seed_differences, dtype=float).mean(axis=0)
    require(values.ndim == 1 and len(values) > 0 and np.isfinite(values).all(), "Invalid seed-paired differences")
    rng = np.random.default_rng(42)
    draws = values[rng.integers(0, len(values), (replicates, len(values)))].mean(axis=1)
    return {"delta": float(values.mean()), "low": float(np.quantile(draws, .025)), "high": float(np.quantile(draws, .975))}


def groups(example):
    gold = example["gold"]
    result = ["all", f"gold_count_{len(gold)}", "gold_exact_12" if gold == [0, 1] else "gold_not_exact_12"]
    if gold:
        result.append("early_only" if max(gold) < 2 else "later_only" if min(gold) >= 2 else "mixed")
    return result


def state_hash(model):
    return paired.state_hash(model)
