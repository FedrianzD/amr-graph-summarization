"""Export E024 threshold selections and generate/evaluate the complete locked dev split."""
import argparse
from datetime import datetime, timezone
import gzip
from importlib.metadata import version
import json
from pathlib import Path
import sqlite3
import time

from rouge_score import rouge_scorer
from e024_amr2text_pilot import ROOT, STUDY, MODEL, PREFIX, read, digest, select_sentences, load_amr, merge_amrs

REVISION = '720b18326f15b74dfa735bb8758e557c646d82b3'
MANIFEST = ROOT / 'datasets/locks/liputan6_train_116663/split_manifest.json'
DATABASE = ROOT / 'data/liputan6/amr_graphs/sqlite/dev.sqlite'
SOURCE = ROOT / 'data/liputan6/source/Liputan6/liputan6/liputan6_data/canonical/dev'
SCORER = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=False)


def token_flags(length):
    return {'input_tokens': length, 'exceeds_512_tokens': length > 512}


def validate_ids(actual, expected):
    if actual != expected or len(set(actual)) != len(actual):
        raise ValueError('Document IDs differ from the exact locked development order')


def score_texts(pairs):
    values = [{k: v.fmeasure for k, v in SCORER.score(ref, prediction).items()}
              for ref, prediction in pairs]
    if not values:
        raise ValueError('No documents to score')
    return {key: sum(row[key] for row in values) / len(values) for key in values[0]}


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def write_rows(path, rows):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def read_rows(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def output_limit_reached(sequence, eos_id):
    return len(sequence) >= 512 and eos_id not in sequence


def read_checkpoint(path):
    if not path.exists():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b'\n'):
        boundary = data.rfind(b'\n') + 1
        path.with_suffix('.incomplete_tail.txt').write_bytes(data[boundary:])
        temporary = path.with_suffix('.repair.tmp')
        temporary.write_bytes(data[:boundary])
        temporary.replace(path)
    return read_rows(path)


def locked_ids():
    ids = [str(i) for i in read(MANIFEST)['dev']]
    if len(ids) != 10972 or len(set(ids)) != len(ids):
        raise ValueError('Unexpected locked dev cohort')
    return ids


def prepare(output):
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}; use --stage generate to resume')
    ids = locked_ids()
    protocol = read(STUDY / 'protocol.json')
    if read(STUDY / 'threshold_locked.json')['threshold'] != 0.5:
        raise ValueError('Threshold lock drift')
    policy = protocol['threshold_grid'].index(0.5)
    records = {}
    with gzip.open(STUDY / 'dev-predictions.jsonl.gz', 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['id'] in records:
                raise ValueError('Duplicate prediction')
            records[row['id']] = row
    if set(records) != set(ids):
        raise ValueError('Saved E024 dev prediction cohort mismatch')
    selections = []
    for doc_id in ids:
        row = records[doc_id]
        source = read(SOURCE / f'{doc_id}.json')
        sentences = [' '.join(s) for s in source['clean_article']]
        reference = ' '.join(' '.join(s) for s in source['clean_summary'])
        if sentences != row['sentences'] or reference != row['reference']:
            raise ValueError(f'Canonical article/reference mismatch: {doc_id}')
        indices = select_sentences(row['logits'], sentences)
        if indices != row['policy_selections'][policy]:
            raise ValueError(f'Threshold selection mismatch: {doc_id}')
        selections.append({'id': doc_id, 'selected_indices': indices,
                           'selected_sentences': [sentences[i] for i in indices],
                           'extractive_summary': ' '.join(sentences[i] for i in indices),
                           'reference_summary': reference})
    output.mkdir(parents=True)
    # Explicit persisted selection file is the input to AMR retrieval.
    write_rows(output / 'dev_selected_sentences.jsonl', selections)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    inputs = []
    with sqlite3.connect(DATABASE.resolve().as_uri() + '?mode=ro', uri=True) as db:
        for row in read_rows(output / 'dev_selected_sentences.jsonl'):
            amrs = [load_amr(db, row['id'], i) for i in row['selected_indices']]
            merged = merge_amrs(amrs)
            tokens = tokenizer(PREFIX + merged, truncation=False, verbose=False)['input_ids']
            inputs.append({'id': row['id'], 'selected_indices': row['selected_indices'],
                           'sentence_ids': [f"{row['id']}_{i}" for i in row['selected_indices']],
                           'original_amrs': amrs, 'merged_amr': merged, **token_flags(len(tokens))})
            if len(inputs) % 1000 == 0:
                print(f'PREPARE {len(inputs)}/{len(ids)}', flush=True)
    write_rows(output / 'dev_amr_inputs.jsonl', inputs)
    for row, graph in zip(selections, inputs):
        row.update(token_flags(graph['input_tokens']))
    write_rows(output / 'dev_selected_sentences.jsonl', selections)
    write_rows(output / 'dev_overlength_inputs.jsonl',
               [{'id': row['id'], **token_flags(row['input_tokens'])} for row in inputs if row['exceeds_512_tokens']])
    files = [MANIFEST, STUDY / 'dev-predictions.jsonl.gz', STUDY / 'protocol.json',
             STUDY / 'threshold_locked.json', DATABASE, Path(__file__),
             Path(__file__).with_name('e024_amr2text_pilot.py')]
    provenance = {'status': 'prepared', 'documents': len(ids), 'split': 'dev', 'threshold': 0.5,
                  'sentence_indices': 'zero-based; source order', 'model': MODEL, 'revision': REVISION,
                  'prefix': PREFIX, 'input_policy': 'complete merged graph; no truncation; flag >512 tokens',
                  'created_utc': datetime.now(timezone.utc).isoformat(),
                  'maximum_input_tokens': max(r['input_tokens'] for r in inputs),
                  'over_512_documents': sum(r['exceeds_512_tokens'] for r in inputs),
                  'inputs_sha256': {str(p.relative_to(ROOT)): digest(p) for p in files},
                  'prepared_files_sha256': {name: digest(output / name) for name in
                                           ['dev_selected_sentences.jsonl', 'dev_amr_inputs.jsonl']},
                  'packages': {p: version(p) for p in ['penman', 'transformers', 'torch', 'tokenizers',
                                                       'sentencepiece', 'protobuf', 'rouge-score']}}
    write_json(output / 'run_details.json', provenance)
    for path in [Path(__file__), Path(__file__).with_name('e024_amr2text_pilot.py')]:
        (output / path.name).write_bytes(path.read_bytes())
    write_json(output / 'split_manifest.json', read(MANIFEST))
    print(f'PREPARED {len(ids)}; >512: {provenance["over_512_documents"]}; max: {provenance["maximum_input_tokens"]}', flush=True)


def generate(output, batch_size):
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    details = read(output / 'run_details.json')
    for name, expected in details['prepared_files_sha256'].items():
        if digest(output / name) != expected:
            raise ValueError(f'Prepared file changed: {name}')
    rows = read_rows(output / 'dev_amr_inputs.jsonl')
    validate_ids([r['id'] for r in rows], locked_ids())
    checkpoint = output / 'generation_checkpoint.jsonl'
    completed = read_checkpoint(checkpoint)
    if len(set(r['id'] for r in completed)) != len(completed) or not set(r['id'] for r in completed) <= set(locked_ids()):
        raise ValueError('Invalid generation checkpoint IDs')
    done = {r['id'] for r in completed}
    pending = sorted([r for r in rows if r['id'] not in done], key=lambda r: (r['input_tokens'], r['id']))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device).eval()
    settings = dict(max_length=512, num_beams=5, repetition_penalty=2.5,
                    length_penalty=1.0, early_stopping=True, do_sample=False)
    identity = {'model': MODEL, 'revision': REVISION, 'prefix': PREFIX, 'decoding': settings,
                'dtype': 'float32', 'seed': 42, 'batch_size': batch_size,
                'runner_sha256': digest(Path(__file__)),
                'merger_sha256': digest(Path(__file__).with_name('e024_amr2text_pilot.py')),
                'prepared_files_sha256': details['prepared_files_sha256']}
    if 'generation_identity' in details and details['generation_identity'] != identity:
        raise ValueError('Cannot resume with changed model/code/decoding/batch configuration')
    if completed and 'generation_identity' not in details:
        raise ValueError('Checkpoint has no recorded generation identity')
    details['generation_identity'] = identity
    details.setdefault('generation_sessions', []).append({'started_utc': datetime.now(timezone.utc).isoformat(),
                                                        'resumed_documents': len(completed)})
    details.update(status='generating', device=device, dtype='float32', seed=42, batch_size=batch_size,
                   hardware=torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU',
                   decoding=settings, resolved_revision=getattr(model.config, '_commit_hash', None))
    write_json(output / 'run_details.json', details)
    started = time.monotonic()

    def run_batch(batch):
        tokens = tokenizer([PREFIX + r['merged_amr'] for r in batch], return_tensors='pt',
                           padding=True, truncation=False, verbose=False)
        with torch.inference_mode():
            result = model.generate(**{k: v.to(device) for k, v in tokens.items()}, **settings)
        text = tokenizer.batch_decode(result, skip_special_tokens=True)
        return [{'id': row['id'], 'generated_summary': summary,
                 **token_flags(row['input_tokens']), 'generation_device': device,
                 'output_tokens': int((sequence != tokenizer.pad_token_id).sum().item()),
                 'output_reached_limit': output_limit_reached(sequence.tolist(), tokenizer.eos_token_id)}
                for row, summary, sequence in zip(batch, text, result)]

    def safe_batch(batch):
        nonlocal device
        try:
            return run_batch(batch)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
        if len(batch) > 1:
            middle = len(batch) // 2
            return safe_batch(batch[:middle]) + safe_batch(batch[middle:])
        # Preserve the full graph even if a single long input exceeds GPU RAM.
        previous = device
        model.to('cpu')
        torch.cuda.empty_cache()
        device = 'cpu'
        try:
            return run_batch(batch)
        finally:
            device = previous
            model.to(device)

    with checkpoint.open('a', encoding='utf-8', buffering=1) as stream:
        for start in range(0, len(pending), batch_size):
            batch = pending[start:start + batch_size]
            results = safe_batch(batch)
            for row in results:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            completed.extend(results)
            elapsed = time.monotonic() - started
            details.update(completed_documents=len(completed), elapsed_current_session_seconds=elapsed,
                           updated_utc=datetime.now(timezone.utc).isoformat())
            write_json(output / 'run_details.json', details)
            print(f'GENERATE {len(completed)}/{len(rows)} | {elapsed:.1f}s | input {batch[-1]["input_tokens"]}', flush=True)
    details['status'] = 'generated'
    write_json(output / 'run_details.json', details)


def evaluate(output):
    selections = read_rows(output / 'dev_selected_sentences.jsonl')
    generated = read_rows(output / 'generation_checkpoint.jsonl')
    ids = locked_ids()
    validate_ids([r['id'] for r in selections], ids)
    if len(generated) != len(ids) or len(set(r['id'] for r in generated)) != len(ids):
        raise ValueError('Generation is incomplete or contains duplicate IDs')
    lookup = {r['id']: r for r in generated}
    validate_ids([doc_id for doc_id in ids if doc_id in lookup], ids)
    outputs = []
    for selection in selections:
        row = {**selection, **lookup[selection['id']]}
        row['rouge_f1'] = {k: v.fmeasure for k, v in SCORER.score(row['reference_summary'], row['generated_summary']).items()}
        outputs.append(row)
    write_rows(output / 'dev_generated_summaries.jsonl', outputs)
    metrics = {'documents': len(outputs), 'aggregation': 'document macro mean F1', 'use_stemmer': False,
               'reference': 'canonical clean_summary', 'text_cleanup': 'none',
               'generated_summary': score_texts([(r['reference_summary'], r['generated_summary']) for r in outputs]),
               'selected_sentences': score_texts([(r['reference_summary'], r['extractive_summary']) for r in outputs]),
               'over_512_documents': sum(r['exceeds_512_tokens'] for r in outputs),
               'empty_outputs': sum(not r['generated_summary'].strip() for r in outputs),
               'outputs_reached_limit': sum(r['output_reached_limit'] for r in outputs)}
    write_json(output / 'dev_rouge_f1.json', metrics)
    with (output / 'dev_rouge_f1.csv').open('w', encoding='utf-8') as stream:
        stream.write('output,documents,rouge1_f1,rouge2_f1,rougeL_f1\n')
        for key in ['generated_summary', 'selected_sentences']:
            stream.write(f'{key},{len(outputs)},' + ','.join(str(metrics[key][k]) for k in ['rouge1', 'rouge2', 'rougeL']) + '\n')
    details = read(output / 'run_details.json')
    details.update(status='completed', completed_documents=len(outputs),
                   completed_utc=datetime.now(timezone.utc).isoformat(),
                   outputs_sha256={name: digest(output / name) for name in
                                   ['dev_selected_sentences.jsonl', 'dev_amr_inputs.jsonl',
                                    'dev_generated_summaries.jsonl', 'dev_rouge_f1.json', 'dev_rouge_f1.csv']})
    write_json(output / 'run_details.json', details)
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/E024/indot5-dev-output')
    parser.add_argument('--stage', choices=['all', 'prepare', 'generate', 'evaluate'], default='all')
    parser.add_argument('--batch-size', type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError('Batch size must be positive')
    if args.stage in ['all', 'prepare']:
        prepare(args.output)
    if args.stage in ['all', 'generate']:
        generate(args.output, args.batch_size)
    if args.stage in ['all', 'evaluate', 'generate']:
        evaluate(args.output)


if __name__ == '__main__':
    main()
