"""Audit whether AMR named entities are grounded in their source sentence.

For every sentence graph, each ``:name`` node's ``:opN`` strings are joined
and looked up in the ``# ::snt`` text (lowercased, punctuation removed,
whole-token match). Each name mention is classified as:

  exact    - the full name appears in the sentence
  partial  - at least one name token appears, but not the full name
  acronym  - no token appears, but the name's initials do ("AS" for
             "Amerika Serikat"); usually a valid expansion
  absent   - none of the above (likely hallucinated, e.g. "Prancis"
             for a sentence about Polri). Translations such as
             "United Nations" for "PBB" also land here.

Usage:
  conda run --name amr-graph-summarization python scripts/data/ne_grounding_audit.py \
      --db data/liputan6/amr_graphs/sqlite/dev.sqlite --split dev \
      --manifest datasets/locks/liputan6_train_193702/split_manifest.json
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path

SNT_RE = re.compile(r"^# ::snt (.*)$", re.MULTILINE)
STR = r'"(?:[^"\\]|\\.)*"'
NAME_RE = re.compile(r":name \(\s*\S+ / \S+((?:\s+:op\d+ " + STR + r")+)\s*\)")
OP_RE = re.compile(r":op(\d+) (" + STR + r")")
# Entity type: concept of the node whose :name follows directly (optionally after :wiki).
TYPED_RE = re.compile(
    r"\(\s*\S+ / (\S+)\s+(?::wiki (?:" + STR + r"|-)\s+)?:name \(\s*\S+ / \S+((?:\s+:op\d+ " + STR + r")+)"
)
NON_ALNUM = re.compile(r"[^0-9a-z]+")


def norm(text: str) -> str:
    return " " + " ".join(NON_ALNUM.sub(" ", text.lower()).split()) + " "


def names_in(graph: str) -> list[tuple[str, str]]:
    types = {m.group(2): m.group(1) for m in TYPED_RE.finditer(graph)}
    out = []
    for m in NAME_RE.finditer(graph):
        ops = sorted((int(i), json.loads(s)) for i, s in OP_RE.findall(m.group(1)))
        out.append((" ".join(s for _, s in ops), types.get(m.group(1), "?")))
    return out


def classify(name: str, sent_norm: str) -> str:
    n = norm(name)
    if n.strip() == "":
        return "absent"
    if n in sent_norm:
        return "exact"
    sent_tokens = set(sent_norm.split())
    if any(t in sent_tokens for t in n.split()):
        return "partial"
    initials = "".join(t[0] for t in n.split())
    return "acronym" if len(initials) >= 2 and initials in sent_tokens else "absent"


def write_xlsx(path: Path, table: list[tuple]) -> None:
    from openpyxl import Workbook  # only needed for this output

    wb = Workbook()
    ws = wb.active
    ws.title = "flagged"
    ws.append(["sentence_id", "doc_id", "status", "entity_type", "name", "sentence"])
    for row in table:
        ws.append(row)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    for col, width in zip("ABCDEF", (12, 9, 9, 22, 28, 120)):
        ws.column_dimensions[col].width = width
    wb.save(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", required=True)
    ap.add_argument("--split", required=True, choices=["train", "dev", "test"])
    ap.add_argument("--manifest", help="split_manifest.json; restrict to its doc IDs for --split")
    ap.add_argument("--out-dir", default="tools/artifacts/ne_grounding")
    ap.add_argument("--top", type=int, default=30)
    args = ap.parse_args()

    keep = None
    if args.manifest:
        keep = {str(d) for d in json.loads(Path(args.manifest).read_text("utf-8"))[args.split]}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    txt_path = out_dir / f"{args.split}_flagged.amr.txt"
    xlsx_path = out_dir / f"{args.split}_flagged.xlsx"

    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    rows = con.execute("SELECT doc_id, sentence_id, amr_penman FROM graphs WHERE split = ?", (args.split,))

    n_sent = n_with_ne = n_with_absent = n_with_bad = 0
    docs_seen: set[str] = set()
    mentions = Counter()
    absent_names = Counter()
    absent_types = Counter()
    table = []  # one row per flagged entity, for the Excel sheet
    with txt_path.open("w", encoding="utf-8") as txt:
        for doc_id, sid, graph in rows:
            if keep is not None and str(doc_id) not in keep:
                continue
            docs_seen.add(str(doc_id))
            n_sent += 1
            names = names_in(graph)
            if not names:
                continue
            n_with_ne += 1
            m = SNT_RE.search(graph)
            sent = m.group(1) if m else ""
            sent_norm = norm(sent)
            bad = []
            for name, etype in names:
                st = classify(name, sent_norm)
                mentions[st] += 1
                if st == "absent":
                    absent_names[name] += 1
                    absent_types[etype] += 1
                if st in ("absent", "partial"):
                    bad.append((st, etype, name))
                    table.append((sid, str(doc_id), st, etype, name, sent))
            if not bad:
                continue
            n_with_bad += 1
            n_with_absent += any(st == "absent" for st, _, _ in bad)
            # AMR-style block with the flagged entities as comment lines after ::snt.
            flags = "\n".join(f'# ::flagged {st} "{name}" ({etype})' for st, etype, name in bad)
            if m:
                graph = graph[: m.end()] + "\n" + flags + graph[m.end():]
            else:
                graph = flags + "\n" + graph
            txt.write(graph.rstrip() + "\n\n")

    write_xlsx(xlsx_path, table)

    total_m = sum(mentions.values()) or 1
    summary = {
        "split": args.split,
        "db": args.db,
        "manifest": args.manifest,
        "documents": len(docs_seen),
        "manifest_documents": len(keep) if keep is not None else None,
        "sentences": n_sent,
        "sentences_with_ne": n_with_ne,
        "sentences_with_absent_ne": n_with_absent,
        "sentences_with_absent_or_partial_ne": n_with_bad,
        "ne_mentions": dict(mentions),
        "ne_mention_pct": {k: round(100 * v / total_m, 2) for k, v in mentions.items()},
        "top_absent_names": absent_names.most_common(args.top),
        "top_absent_entity_types": absent_types.most_common(args.top),
        "flagged_amr_txt": str(txt_path),
        "flagged_xlsx": str(xlsx_path),
    }
    (out_dir / f"{args.split}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), "utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
