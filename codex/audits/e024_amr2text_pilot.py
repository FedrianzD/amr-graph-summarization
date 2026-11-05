"""Fixed E024 threshold-0.5 AMR-to-text pilot; never modifies source artifacts."""
import argparse
import gzip
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import sqlite3

import penman
from penman.models.noop import NoOpModel

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / 'runs/E024/oracle-threshold-study'
MODEL = 'fabhiansan/indoT5-AMRToTextGenerator'
PREFIX = 'translate graph to indonesian: '
PM = NoOpModel()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def select_sentences(logits, sentences):
    if len(logits) != len(sentences) or not logits or not all(math.isfinite(x) for x in logits):
        raise ValueError('Invalid saved logits/sentences')
    chosen, used = [], set()
    for i in sorted(range(len(logits)), key=lambda i: (-logits[i], i)):
        # sigmoid(logit) >= 0.5 is equivalent to logit >= 0.
        if chosen and logits[i] < 0:
            continue
        words = sentences[i].lower().split()
        trigrams = set(zip(words, words[1:], words[2:]))
        if used & trigrams:
            continue
        chosen.append(i)
        used.update(trigrams)
        if len(chosen) == 2:
            break
    return sorted(chosen)


def merge_amrs(texts):
    if len(texts) not in (1, 2):
        raise ValueError('Expected one or two sentence graphs')
    triples, roots = [], []
    for number, text in enumerate(texts, 1):
        graphs = penman.loads(text, model=PM)
        if len(graphs) != 1 or not graphs[0].top:
            raise ValueError('Expected one rooted graph per sentence')
        graph = graphs[0]
        names = {v: f's{number}_{v}' for v in graph.variables()}
        for source, role, target in graph.triples:
            triples.append((names[source], role, names.get(target, target) if role != ':instance' else target))
        roots.append(names[graph.top])
    if len(roots) == 2:
        triples = [('document', ':instance', 'multi-sentence'),
                   ('document', ':snt1', roots[0]), ('document', ':snt2', roots[1])] + triples
    merged = penman.Graph(triples, top='document' if len(roots) == 2 else roots[0])
    encoded = penman.encode(merged, model=PM)
    decoded = penman.decode(encoded, model=PM)
    if set(decoded.triples) != set(merged.triples) or decoded.top != merged.top:
        raise ValueError('Merged graph failed round-trip verification')
    return encoded


def load_amr(db, doc_id, index):
    records = db.execute('SELECT sentence_id,amr_penman FROM graphs WHERE split=? AND doc_id=? AND sent_idx=?',
                         ('dev', doc_id, index)).fetchall()
    if len(records) != 1 or records[0][0] != f'{doc_id}_{index}' or not records[0][1].strip():
        raise ValueError(f'Missing/ambiguous AMR: {doc_id}_{index}')
    return records[0][1]


def prepare(limit, database):
    manifest_path = ROOT / 'datasets/locks/liputan6_train_116663/split_manifest.json'
    manifest = read(manifest_path)
    dev = manifest['dev']
    if limit < 1 or limit > len(dev):
        raise ValueError('Invalid pilot size')
    protocol = read(STUDY / 'protocol.json')
    if read(STUDY / 'threshold_locked.json')['threshold'] != 0.5:
        raise ValueError('E024 threshold changed')
    policy_index = protocol['threshold_grid'].index(0.5)
    wanted = [str(x) for x in dev[:limit]]
    found = {}
    with gzip.open(STUDY / 'dev-predictions.jsonl.gz', 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if str(row['id']) in wanted:
                if str(row['id']) in found:
                    raise ValueError('Duplicate prediction ID')
                found[str(row['id'])] = row
    results = []
    with sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True) as db:
        for doc_id in wanted:
            row = found[doc_id]
            selected = select_sentences(row['logits'], row['sentences'])
            if selected != row['policy_selections'][policy_index]:
                raise ValueError(f'Saved selection mismatch: {doc_id}')
            originals = []
            for index in selected:
                originals.append(load_amr(db, doc_id, index))
            results.append({'id': doc_id, 'selected_indices': selected,
                            'selected_sentences': [row['sentences'][i] for i in selected],
                            'selected_logits': [row['logits'][i] for i in selected],
                            'reference': row['reference'], 'original_amrs': originals,
                            'merged_amr': merge_amrs(originals)})
    return results, manifest_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=10)
    parser.add_argument('--database', type=Path, default=ROOT / 'data/liputan6/amr_graphs/sqlite/dev.sqlite')
    parser.add_argument('--output', type=Path, default=ROOT / 'artifacts/E024/amr2text-dev10')
    parser.add_argument('--generate', action='store_true')
    parser.add_argument('--allow-download', action='store_true')
    parser.add_argument('--revision', default='main')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f'Refusing to overwrite {args.output}')
    rows, manifest = prepare(args.limit, args.database)
    args.output.mkdir(parents=True)
    provenance = {'status': 'prepared', 'split': 'dev', 'selection': 'first N locked dev IDs',
                  'threshold': 0.5, 'model': MODEL, 'requested_revision': args.revision,
                  'prefix': PREFIX, 'documents': len(rows),
                  'inputs': {str(p.relative_to(ROOT)): digest(p) for p in
                             [manifest, STUDY / 'protocol.json', STUDY / 'threshold_locked.json',
                              STUDY / 'dev-predictions.jsonl.gz', args.database, Path(__file__)]},
                  'packages': {'penman': version('penman')}}

    def save():
        for filename, value in [('predictions.json', rows), ('provenance.json', provenance)]:
            (args.output / filename).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    save()
    if args.generate:
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            options = {'revision': args.revision, 'local_files_only': not args.allow_download}
            tokenizer = AutoTokenizer.from_pretrained(MODEL, **options)
            provenance['tokenizer_revision'] = tokenizer.init_kwargs.get('_commit_hash')
            provenance['packages'].update({p: version(p) for p in
                                          ['torch', 'transformers', 'tokenizers', 'sentencepiece', 'protobuf']})
            inputs = [tokenizer(PREFIX + r['merged_amr'], return_tensors='pt', truncation=False) for r in rows]
            for row, tokens in zip(rows, inputs):
                row['input_tokens'] = tokens['input_ids'].shape[1]
            oversized = [(r['id'], r['input_tokens']) for r in rows if r['input_tokens'] > 512]
            if oversized:
                raise ValueError(f'Inputs exceed 512 tokens: {oversized}')
            model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, **options)
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            model.to(device).eval()
            settings = dict(max_length=512, num_beams=5, repetition_penalty=2.5,
                            length_penalty=1.0, early_stopping=True, do_sample=False)
            provenance.update(resolved_revision=getattr(model.config, '_commit_hash', None),
                              decoding=settings, device=device,
                              hardware=torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU')
            provenance['packages'].update({p: version(p) for p in ['torch', 'transformers', 'tokenizers']})
            with torch.inference_mode():
                for row, tokens in zip(rows, inputs):
                    generated = model.generate(**{k: v.to(device) for k, v in tokens.items()}, **settings)
                    row['generated_summary'] = tokenizer.decode(generated[0], skip_special_tokens=True)
                    save()
            provenance['status'] = 'completed'
        except Exception as exc:
            provenance.update(status='generation_failed', error=f'{type(exc).__name__}: {exc}')
            save()
            raise
        save()
    print(f"{provenance['status']}: {len(rows)} documents -> {args.output}")


if __name__ == '__main__':
    main()
