"""Remove boilerplate from model-selected summary sentences and report the cleaned ROUGE.

Rules live in cleaning_rules.json (add, remove or toggle them there) and can be changed per run:
  --enable NAME / --disable NAME      toggle a rule from the file
  --add NAME=REGEX [--action drop]    add a rule for this run only (strip by default, scope any)
  --list-rules                        show the active rules and exit

Input is JSONL, one document per line:
  {"id": "123", "sentences": ["Liputan6 . com , Manila : ...", "..."], "reference": "..."}
`sentences` are the selected sentences (tokens joined by spaces) in output order; a plain
`"summary": "..."` string is treated as one sentence. `reference` is optional; without it only the
cleaned text is written. Output JSONL adds raw_summary, cleaned_summary, applied rules and, with a
reference, raw/cleaned ROUGE-1/2/L precision, recall and F1. Aggregate (macro-mean, 0-100) goes to stdout.

Sentences that would become empty keep their original text, and a summary whose sentences would all
be dropped is returned unchanged, so a document never ends up with an empty summary.

  conda run --name generate_amr python scripts/liputan6/data/clean_summary.py --input preds.jsonl --output cleaned.jsonl
  conda run --name generate_amr python scripts/liputan6/data/clean_summary.py --input preds.jsonl --output cleaned.jsonl --disable jakarta_dateline --enable any_city_dateline
"""
import argparse
import json
import re
import sys
from pathlib import Path

RULES_FILE = Path(__file__).with_name("cleaning_rules.json")
FLAGS = {"": 0, "IGNORECASE": re.IGNORECASE}
ROUGE_NAMES = ("rouge1", "rouge2", "rougeL")
METRICS = [f"{n}_{p}" for n in ROUGE_NAMES for p in ("precision", "recall", "f1")]


class Rule:
    def __init__(self, name, regex, action="strip", scope="any", flags="", enabled=True, description=""):
        if action not in ("strip", "drop") or scope not in ("first", "any") or flags not in FLAGS:
            raise ValueError(f"Bad rule {name!r}: action={action} scope={scope} flags={flags}")
        self.name, self.action, self.scope, self.enabled = name, action, scope, enabled
        self.regex, self.flags, self.description = regex, flags, description
        self.compiled = re.compile(regex, FLAGS[flags])


def load_rules(path=RULES_FILE):
    rules = [Rule(**r) for r in json.loads(Path(path).read_text(encoding="utf-8"))["rules"]]
    if len({r.name for r in rules}) != len(rules):
        raise ValueError("Duplicate rule names")
    return rules


class Cleaner:
    def __init__(self, rules):
        self.rules = [r for r in rules if r.enabled]

    def clean_sentences(self, sentences):
        """Return (cleaned sentence list, names of rules that changed something)."""
        out, applied = [], []
        for index, original in enumerate(sentences):
            text, dropped = original, False
            for rule in self.rules:
                if rule.scope == "first" and index != 0:
                    continue
                if rule.action == "drop":
                    if rule.compiled.search(text):
                        dropped = True
                        applied.append(rule.name)
                        break
                else:
                    stripped, n = rule.compiled.subn("", text, count=1)
                    if n and stripped.strip():
                        text = stripped.strip()
                        applied.append(rule.name)
            if not dropped:
                out.append(text)
        return (out, applied) if out else (list(sentences), [])

    def clean_summary(self, sentences):
        cleaned, applied = self.clean_sentences(sentences)
        return " ".join(cleaned), applied


def build_cleaner(args):
    rules = load_rules(args.rules)
    names = {r.name for r in rules}
    for name in args.enable + args.disable:
        if name not in names:
            raise SystemExit(f"Unknown rule {name!r}; known: {', '.join(sorted(names))}")
    for rule in rules:
        if rule.name in args.enable:
            rule.enabled = True
        if rule.name in args.disable:
            rule.enabled = False
    for spec in args.add:
        name, _, regex = spec.partition("=")
        if not regex or name in names:
            raise SystemExit(f"--add needs NEW_NAME=REGEX, got {spec!r}")
        rules.append(Rule(name, regex, action=args.action, scope=args.scope, flags="IGNORECASE" if args.ignore_case else ""))
        names.add(name)
    return rules, Cleaner(rules)


def score(scorer, reference, text):
    result = scorer.score(reference, text)
    return {f"{n}_{p}": getattr(result[n], attr) for n in ROUGE_NAMES
            for p, attr in (("precision", "precision"), ("recall", "recall"), ("f1", "fmeasure"))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rules", type=Path, default=RULES_FILE)
    parser.add_argument("--enable", action="append", default=[], metavar="NAME")
    parser.add_argument("--disable", action="append", default=[], metavar="NAME")
    parser.add_argument("--add", action="append", default=[], metavar="NAME=REGEX")
    parser.add_argument("--action", choices=["strip", "drop"], default="strip", help="action for --add rules")
    parser.add_argument("--scope", choices=["first", "any"], default="any", help="scope for --add rules")
    parser.add_argument("--ignore-case", action="store_true", help="case-insensitive --add rules")
    parser.add_argument("--list-rules", action="store_true")
    args = parser.parse_args(argv)
    rules, cleaner = build_cleaner(args)
    if args.list_rules:
        for r in rules:
            print(f"[{'x' if r.enabled else ' '}] {r.name:<18} {r.action:<5} {r.scope:<5} {r.regex}")
        return
    if not (args.input and args.output):
        parser.error("--input and --output are required")
    scorer = None
    totals, n_docs, n_scored, n_changed = {m: [0.0, 0.0] for m in METRICS}, 0, 0, 0
    with args.input.open(encoding="utf-8-sig") as src, args.output.open("w", encoding="utf-8") as dst:
        for line in filter(str.strip, src):
            row = json.loads(line)
            sentences = row["sentences"] if "sentences" in row else [row["summary"]]
            raw = " ".join(sentences)
            cleaned, applied = cleaner.clean_summary(sentences)
            out = {"id": row.get("id"), "raw_summary": raw, "cleaned_summary": cleaned,
                   "changed": raw != cleaned, "applied_rules": applied}
            n_docs, n_changed = n_docs + 1, n_changed + out["changed"]
            if row.get("reference"):
                if scorer is None:
                    from rouge_score import rouge_scorer
                    scorer = rouge_scorer.RougeScorer(list(ROUGE_NAMES), use_stemmer=False)
                out["raw_metrics"] = score(scorer, row["reference"], raw)
                out["cleaned_metrics"] = score(scorer, row["reference"], cleaned)
                n_scored += 1
                for m in METRICS:
                    totals[m][0] += out["raw_metrics"][m]
                    totals[m][1] += out["cleaned_metrics"][m]
            dst.write(json.dumps(out, ensure_ascii=False) + "\n")
    print(f"documents {n_docs:,}; changed {n_changed:,}; active rules: {', '.join(r.name for r in rules if r.enabled) or 'none'}")
    if n_scored:
        print(f"macro mean over {n_scored:,} scored documents (0-100)")
        print(f"{'metric':<18}{'raw':>10}{'cleaned':>10}{'delta':>9}")
        for m in METRICS:
            raw, cleaned = (100 * v / n_scored for v in totals[m])
            print(f"{m:<18}{raw:>10.4f}{cleaned:>10.4f}{cleaned - raw:>+9.4f}")


if __name__ == "__main__":
    sys.exit(main())
