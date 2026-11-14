"""Prepare E022: E019 trained from scratch on all AMR-complete train documents.

Reuse the verified E016 shards; transfer only extra train records. No test inputs
are read. All eligible documents must have features and stored SMATCH matrices.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from collections import Counter
from contextlib import closing
import hashlib
import importlib.util
import logging
import json
from pathlib import Path
import shutil
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/liputan6
import project_layout  # noqa: E402

project_layout.add_script_dirs()
from project_layout import run_file  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'experiments/archive/E016/inputs'
OUT = ROOT / 'datasets/bundles/liputan6_full_116663'
PARENT = ROOT / 'experiments/archive/E019/runs/s42'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def oracle(job):
    """Exact greedy policy from the frozen notebook; independent of model scores."""
    doc_id, sentences, reference, settings = job
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(['rouge1'], use_stemmer=False)
    selected, best = [], 0.0
    for _ in range(min(settings['max_sentences'], len(sentences))):
        candidate_index, candidate_score = None, best
        for index in range(len(sentences)):
            if index in selected:
                continue
            text = ' '.join(sentences[i] for i in sorted(selected + [index]))
            score = scorer.score(reference, text)['rouge1'].fmeasure
            if score > candidate_score + settings['epsilon']:
                candidate_index, candidate_score = index, score
        if candidate_index is None:
            break
        selected.append(candidate_index)
        best = candidate_score
    return doc_id, sorted(selected)


def audit(local_config, parent_manifest):
    source = Path(local_config['source_root'])
    with closing(sqlite3.connect(f"file:{Path(local_config['train_amr_db']).as_posix()}?mode=ro", uri=True)) as db:
        stats = {str(row[0]): row[1:] for row in db.execute("""
            SELECT doc_id, COUNT(*), COUNT(DISTINCT sent_idx), MIN(sent_idx), MAX(sent_idx),
              SUM(CASE WHEN sentence_id = doc_id || '_' || sent_idx THEN 0 ELSE 1 END)
            FROM graphs WHERE split='train' GROUP BY doc_id
        """)}
    reasons, eligible = Counter(), []
    def check(item):
        doc_id, values = item
        path = source / 'train' / f'{doc_id}.json'
        if not path.is_file():
            return doc_id, 'not_canonical_train'
        document = json.loads(path.read_text(encoding='utf-8-sig'))
        n = len(document['clean_article'])
        if n < 1 or values != (n, n, 0, n - 1, 0):
            return doc_id, 'incomplete_or_misaligned'
        return doc_id, None
    with ThreadPoolExecutor(max_workers=16) as workers:
        for number, (doc_id, reason) in enumerate(workers.map(check, sorted(stats.items())), 1):
            if reason:
                reasons[reason] += 1
            else:
                eligible.append(doc_id)
            if number % 10000 == 0:
                print(f'AUDIT {number:,}/{len(stats):,} AMR documents; complete={len(eligible):,}', flush=True)
    wanted = set(eligible)
    assert set(parent_manifest['train']) <= wanted, 'Some parent train documents are no longer complete'
    assert not wanted.intersection(parent_manifest['dev'] + parent_manifest['test'])
    # Preserve E019's first 50k order, then append all remaining complete IDs deterministically.
    train = parent_manifest['train'] + sorted(wanted - set(parent_manifest['train']), key=lambda s: (len(s), s))
    report = {'experiment': 'E022', 'parent': 'E019', 'amr_documents': len(stats),
              'train_documents': len(train), 'additional_documents': len(train) - len(parent_manifest['train']),
              'excluded': dict(reasons), 'selection': 'all canonical train documents with exact AMR sentence indices; no factuality cutoff',
              'eligibility': 'count=distinct=n; min=0; max=n-1; sentence_id=doc_id_sent_idx',
              'semantic_amr_quality_verified': False}
    return dict(parent_manifest, train=train), report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--reuse-audit', action='store_true', help='Reuse the just-verified cohort; refuse if the AMR database changed since the audit')
    parser.add_argument('--build-missing', action='store_true', help='Build missing SMATCH matrices separately; never change original matrices')
    parser.add_argument('--exclude-invalid', action='store_true', help='User-authorized exclusion of documents whose missing matrices fail data validation')
    args = parser.parse_args()
    import numpy as np
    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    local_config = json.loads((ROOT / 'experiments/archive/E007/runs/s42/config/config.json').read_text())
    parent = json.loads(run_file(PARENT, 'config.json').read_text())
    old_manifest = json.loads(run_file(PARENT, 'split_manifest.json').read_text())
    if args.reuse_audit:
        audit_path = OUT / 'coverage_report.json'
        assert Path(local_config['train_amr_db']).stat().st_mtime_ns <= audit_path.stat().st_mtime_ns, 'AMR database changed; repeat audit'
        manifest = json.loads((OUT / 'split_manifest.json').read_text())
        coverage = json.loads(audit_path.read_text())
        assert coverage['experiment'] == 'E022' and len(manifest['train']) == coverage['train_documents']
        assert manifest['dev'] == old_manifest['dev'] and manifest['test'] == old_manifest['test']
        assert set(old_manifest['train']) <= set(manifest['train'])
        assert len(set(manifest['train'])) == len(manifest['train'])
    else:
        manifest, coverage = audit(local_config, old_manifest)
    with np.load(Path(local_config['adjacency_root']) / 'train.npz', allow_pickle=False) as matrices:
        missing = sorted(set(manifest['train']) - set(matrices.files))
    coverage['missing_stored_adjacency_documents'] = len(missing)
    coverage['missing_stored_adjacency_sample'] = missing[:20]
    save(OUT / 'missing_adjacency_ids.json', missing)
    save(OUT / 'coverage_report.json', coverage)
    save(OUT / 'split_manifest.json', manifest)
    print(json.dumps(coverage), flush=True)
    if args.audit_only:
        return
    if missing and args.build_missing:
        # Reuse the maintained targeted SQLite SMATCH implementation and settings.
        spec = importlib.util.spec_from_file_location('smatch_builder', project_layout.script_file('build_smatch_adjacency.py', __file__))
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        ids_csv = OUT / 'missing_adjacency_ids.csv'
        ids_csv.write_text('id\n' + '\n'.join(missing) + '\n', encoding='utf-8')
        if args.exclude_invalid:
            logging.getLogger('penman').setLevel(logging.ERROR)
            rejection_path = OUT / 'excluded_invalid_documents.json'
            rejected = json.loads(rejection_path.read_text()) if rejection_path.exists() else {}
            generated = []
            for number, doc_id in enumerate(missing, 1):
                if doc_id in rejected:
                    continue
                one_id = OUT / 'current_missing_id.csv'
                one_id.write_text(f'id\n{doc_id}\n', encoding='utf-8')
                try:
                    result = builder.process_sqlite(Path(local_config['train_amr_db']), 'train', one_id,
                        Path(local_config['source_root']), OUT / 'adjacency', None)
                    generated.extend(result['documents'])
                except ValueError as exc:
                    if not str(exc).startswith(('SMATCH scores outside [0, 1]', 'Nonfinite', 'Invalid stored AMR:',
                                                'Incomplete or misaligned AMR indices:')):
                        raise
                    rejected[doc_id] = {'reason': str(exc), 'action': 'excluded, no original data changed'}
                    save(rejection_path, rejected)
                    print(f'EXCLUDE {doc_id}: {exc}', flush=True)
                if number % 100 == 0 or number == len(missing):
                    print(f'ADJACENCY {number:,}/{len(missing):,}; invalid={len(rejected)}', flush=True)
            save(OUT / 'additional_adjacency_generation.json', generated)
            assert not (set(rejected) & set(old_manifest['train'])), 'Parent cohort unexpectedly affected'
            manifest['train'] = [doc_id for doc_id in manifest['train'] if doc_id not in rejected]
            coverage['amr_index_complete_before_validation'] = coverage['train_documents']
            coverage.update(train_documents=len(manifest['train']), additional_documents=len(manifest['train']) - len(old_manifest['train']),
                            invalid_documents_excluded=len(rejected), exclusion_policy='exclude failed data validation; no repairs or clipping')
            save(rejection_path, rejected)
            save(OUT / 'coverage_report.json', coverage)
            save(OUT / 'split_manifest.json', manifest)
        else:
            builder.process_sqlite(Path(local_config['train_amr_db']), 'train', ids_csv,
                                   Path(local_config['source_root']), OUT / 'adjacency', None)
    elif missing:
        raise FileNotFoundError(f'{len(missing):,} complete AMR documents lack stored SMATCH adjacency; see missing_adjacency_ids.json. No documents silently dropped.')
    if (OUT / 'bundle_manifest.json').exists():
        raise FileExistsError('Completed E022 bundle exists; preserve it')
    settings = parent['oracle']
    assert settings['metric'] == 'rouge1_f1' and settings['max_sentences'] == 2 and not settings['use_stemmer']
    old_report = json.loads((BASE / 'bundle_manifest.json').read_text())
    parts = [dict(part, source='base') for part in old_report['parts']]
    wanted = set(manifest['train']) - set(old_manifest['train'])
    seen, buffer, part_number = set(), [], 0
    totals = dict(old_report['train_labels'])
    source = Path(local_config['source_root'])
    oracle_dir = OUT / 'oracle_cache/train'
    oracle_dir.mkdir(parents=True, exist_ok=True)
    def flush():
        nonlocal part_number, buffer
        part_number += 1
        target = OUT / f'train_extra_{part_number:02d}.pt'
        # An interrupted preparation may leave complete shards; regenerate only identical bytes.
        torch.save(buffer, target)
        chunks = []
        with target.open('rb') as handle:
            for number, content in enumerate(iter(lambda: handle.read(80 * 1024 * 1024), b''), 1):
                piece = target.with_name(target.name + f'.part{number:02d}')
                piece.write_bytes(content)
                chunks.append({'name': piece.name, 'bytes': len(content), 'sha256': hashlib.sha256(content).hexdigest()})
        parts.append({'name': target.name, 'split': 'train', 'source': 'extra', 'documents': len(buffer),
                      'bytes': target.stat().st_size, 'sha256': digest(target), 'chunks': chunks})
        print(f'PACKED {len(seen):,}/{len(wanted):,} extras; {target.name}', flush=True)
        buffer = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool, np.load(
            Path(local_config['adjacency_root']) / 'train.npz', allow_pickle=False) as matrices:
        for feature_path in local_config['features']['train']:
            print(f'Loading features: {feature_path}', flush=True)
            records = torch.load(feature_path, map_location='cpu', weights_only=True)
            jobs, pending = [], []
            for row in records:
                doc_id = str(row['id'])
                if doc_id not in wanted:
                    continue
                if doc_id in seen:
                    raise ValueError(f'Duplicate train feature ID: {doc_id}')
                seen.add(doc_id)
                doc = json.loads((source / 'train' / f'{doc_id}.json').read_text(encoding='utf-8-sig'))
                sentences = [' '.join(words) for words in doc['clean_article']]
                reference = ' '.join(' '.join(words) for words in doc['clean_summary'])
                n = len(sentences)
                raw = row['embeddings'].float().contiguous().clone()
                a = matrices[doc_id] if doc_id in matrices else np.load(OUT / 'adjacency/train' / f'{doc_id}.npy', allow_pickle=False)
                assert raw.shape == (n, 768) and a.shape == (n, n), doc_id
                assert torch.isfinite(raw).all() and np.isfinite(a).all(), doc_id
                assert (a >= 0).all() and (a <= 1 + 1e-5).all() and np.allclose(a, a.T, atol=1e-5, rtol=0), doc_id
                signature = hashlib.sha256(json.dumps({'sentences': sentences, 'reference': reference,
                    'settings': settings}, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
                pending.append({'id': doc_id, 'embeddings': raw, 'adjacency': torch.from_numpy(a.astype(np.float32)),
                                'sentences': sentences, 'reference': reference, 'oracle_signature': signature})
                jobs.append((doc_id, sentences, reference, settings))
                if len(jobs) == 1000:
                    finish_jobs(pool, jobs, pending, oracle_dir, settings, buffer, totals)
                    jobs, pending = [], []
                    if len(buffer) >= 5000:
                        flush()
            if jobs:
                finish_jobs(pool, jobs, pending, oracle_dir, settings, buffer, totals)
            del records
    assert seen == wanted, f'Missing features for {len(wanted - seen)} complete documents: {sorted(wanted - seen)[:20]}'
    if buffer:
        flush()
    shutil.copy2(run_file(PARENT, 'train_gcn.source.ipynb'), OUT / 'train_gcn.source.ipynb')
    shutil.copy2(run_file(PARENT, 'config.json'), OUT / 'parent_config.json')
    shutil.copy2(Path(__file__).with_name('train_gcn.py'), OUT / 'train_gcn.py')
    manifest_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    files = {name: {'bytes': (OUT / name).stat().st_size, 'sha256': digest(OUT / name)} for name in
             ('train_gcn.source.ipynb', 'parent_config.json', 'split_manifest.json', 'coverage_report.json', 'train_gcn.py',
              'excluded_invalid_documents.json') if (OUT / name).is_file()}
    report = {'experiment': 'E022', 'parent': 'E019', 'parts': parts, 'files': files,
              'split_manifest_sha256': manifest_hash, 'train_labels': totals, 'coverage': coverage,
              'test_evaluation': False, 'amr_coverage_verified': True, 'checkpoint_policy': 'best.pt only'}
    save(OUT / 'bundle_manifest.json', report)
    print('E022 BUNDLE READY', json.dumps({'train': len(manifest['train']), 'labels': totals}), flush=True)


def finish_jobs(pool, jobs, pending, cache_dir, settings, buffer, totals):
    cached, todo = {}, []
    by_id = {row['id']: row for row in pending}
    for job in jobs:
        path = cache_dir / f'{job[0]}.json'
        if path.is_file():
            entry = json.loads(path.read_text(encoding='utf-8'))
            assert entry['signature'] == by_id[job[0]]['oracle_signature'] and entry['settings'] == settings
            cached[job[0]] = entry['indices']
        else:
            todo.append(job)
    for doc_id, gold in pool.map(oracle, todo, chunksize=20):
        cached[doc_id] = gold
        save(cache_dir / f'{doc_id}.json', {'signature': by_id[doc_id]['oracle_signature'], 'settings': settings, 'indices': gold})
    for row in pending:
        row['gold'] = cached[row['id']]
        totals['positive'] += len(row['gold'])
        totals['negative'] += len(row['sentences']) - len(row['gold'])
        buffer.append(row)
    print(f'LABELLED batch={len(jobs):,}; train positives={totals["positive"]:,}', flush=True)


if __name__ == '__main__':
    main()
