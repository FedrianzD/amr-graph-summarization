"""Build a standalone train/dev/test bundle for a locked Liputan6 cohort.

Record format matches datasets/bundles/liputan6_full_116663: one record per document with
``id``, ``embeddings`` (768-d SBERT, float32), ``adjacency`` (SMATCH, float32), ``sentences``,
``reference``, ``gold`` (ROUGE-1 greedy oracle, max 2) and ``oracle_signature``.

Inputs are the locked ``split_manifest.json`` in the output folder, Lina's feature shards,
the per-split adjacency NPZ files and the canonical JSON. Any selected document that lacks a
feature row, a matrix or a valid shape stops the build; nothing is dropped or repaired.
Shards are written in feature-file order, not manifest order: loaders must order by manifest.
"""
import argparse
import hashlib
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_full_cohort_bundle import oracle  # noqa: E402  exact frozen greedy policy

SHARD = 5000
BUNDLE_FILES = ('split_manifest.json', 'parent_config.json', 'coverage_report.json', 'train_gcn.source.ipynb')
OLD_BUNDLE = ROOT / 'datasets/bundles/liputan6_full_116663'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    temporary = Path(str(path) + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def finalize(out):
    """Refresh the checksummed non-shard files of a finished bundle and verify every shard."""
    report = json.loads((out / 'bundle_manifest.json').read_text())
    shutil.copy2(OLD_BUNDLE / 'train_gcn.source.ipynb', out / 'train_gcn.source.ipynb')
    report['files'] = {name: {'bytes': (out / name).stat().st_size, 'sha256': digest(out / name)} for name in BUNDLE_FILES}
    for part in report['parts']:
        path = out / part['name']
        assert path.stat().st_size == part['bytes'] and digest(path) == part['sha256'], part['name']
    save_json(out / 'bundle_manifest.json', report)
    print('FINALIZED', {s: sum(p['documents'] for p in report['parts'] if p['split'] == s) for s in ('train', 'dev', 'test')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'datasets/bundles/liputan6_full_193702')
    parser.add_argument('--cache-dir', type=Path, default=ROOT / 'data/liputan6/oracle_cache_full193702',
                        help='per-document oracle cache, kept outside the bundle')
    parser.add_argument('--splits', nargs='+', default=['dev', 'test', 'train'])
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--finalize-only', action='store_true',
                        help='re-checksum the bundle files (adds the frozen training notebook) without rebuilding shards')
    parser.add_argument('--limit', type=int, help='smoke test: only the first N manifest IDs per split; writes nothing final')
    args = parser.parse_args()
    import numpy as np
    import torch

    out = args.out
    if args.finalize_only:
        finalize(out)
        return
    manifest = json.loads((out / 'split_manifest.json').read_text())
    parent = json.loads((OLD_BUNDLE / 'parent_config.json').read_text())
    settings = parent['oracle']
    assert settings['metric'] == 'rouge1_f1' and settings['max_sentences'] == 2 and not settings['use_stemmer']
    config = json.loads((ROOT / 'experiments/archive/E007/runs/s42/config/config.json').read_text())
    source = Path(config['source_root'])
    adjacency_root = Path(config['adjacency_root'])
    features = config['features']
    old_cache = OLD_BUNDLE / 'oracle_cache'
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    parts, labels, sources = [], {}, {}
    pool = ProcessPoolExecutor(max_workers=args.workers)
    for split in args.splits:
        wanted = manifest[split][:args.limit] if args.limit else manifest[split]
        wanted_set, seen, buffer, number = set(wanted), set(), [], 0
        totals = {'positive': 0, 'negative': 0}
        cache = args.cache_dir / split
        cache.mkdir(parents=True, exist_ok=True)

        def flush():
            nonlocal number, buffer
            number += 1
            target = out / f'{split}_{number:02d}.pt'
            if args.limit:
                target = args.cache_dir / f'smoke_{split}_{number:02d}.pt'
            torch.save(buffer, target)
            parts.append({'name': target.name, 'split': split, 'documents': len(buffer),
                          'bytes': target.stat().st_size, 'sha256': digest(target)})
            print(f'WROTE {target.name}: {len(buffer):,} docs; {len(seen):,}/{len(wanted):,}', flush=True)
            buffer = []

        def label(pending):
            jobs, gold = [], {}
            for row in pending:
                found = None
                for folder in (cache, old_cache / split):
                    path = folder / f"{row['id']}.json"
                    if path.is_file():
                        entry = json.loads(path.read_text(encoding='utf-8'))
                        if entry['signature'] == row['oracle_signature'] and entry['settings'] == settings:
                            found = entry['indices']
                            break
                if found is None:
                    jobs.append((row['id'], row['sentences'], row['reference'], settings))
                else:
                    gold[row['id']] = found
            for doc_id, indices in pool.map(oracle, jobs, chunksize=20):
                gold[doc_id] = indices
                row = next(r for r in pending if r['id'] == doc_id)
                save_json(cache / f'{doc_id}.json', {'signature': row['oracle_signature'],
                                                     'settings': settings, 'indices': indices})
            for row in pending:
                row['gold'] = gold[row['id']]
                totals['positive'] += len(row['gold'])
                totals['negative'] += len(row['sentences']) - len(row['gold'])
            return pending

        matrices = np.load(adjacency_root / f'{split}.npz', allow_pickle=False)
        keys = set(matrices.files)
        missing = [d for d in wanted if d not in keys]
        assert not missing, f'{split}: {len(missing)} selected documents lack an adjacency matrix: {missing[:10]}'
        for feature_path in features[split]:
            print(f'Loading features: {feature_path}', flush=True)
            records = torch.load(feature_path, map_location='cpu', weights_only=True)
            pending = []
            for row in records:
                doc_id = str(row['id'])
                if doc_id not in wanted_set:
                    continue
                if doc_id in seen:
                    raise ValueError(f'Duplicate {split} feature ID: {doc_id}')
                seen.add(doc_id)
                doc = json.loads((source / split / f'{doc_id}.json').read_text(encoding='utf-8-sig'))
                sentences = [' '.join(words) for words in doc['clean_article']]
                reference = ' '.join(' '.join(words) for words in doc['clean_summary'])
                n = len(sentences)
                raw = row['embeddings'].float().contiguous().clone()
                a = matrices[doc_id]
                assert raw.shape == (n, 768) and a.shape == (n, n), (split, doc_id, tuple(raw.shape), a.shape, n)
                assert torch.isfinite(raw).all() and np.isfinite(a).all(), doc_id
                assert (a >= 0).all() and (a <= 1 + 1e-5).all() and np.allclose(a, a.T, atol=1e-5, rtol=0), doc_id
                signature = hashlib.sha256(json.dumps({'sentences': sentences, 'reference': reference,
                    'settings': settings}, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
                pending.append({'id': doc_id, 'embeddings': raw, 'adjacency': torch.from_numpy(a.astype(np.float32)),
                                'sentences': sentences, 'reference': reference, 'oracle_signature': signature})
                if len(pending) == 1000:
                    buffer.extend(label(pending))
                    pending = []
                    while len(buffer) >= SHARD:
                        rest = buffer[SHARD:]
                        buffer = buffer[:SHARD]
                        flush()
                        buffer = rest
            if pending:
                buffer.extend(label(pending))
            del records
            while len(buffer) >= SHARD:
                rest = buffer[SHARD:]
                buffer = buffer[:SHARD]
                flush()
                buffer = rest
        if buffer:
            flush()
        assert seen == wanted_set, f'{split}: missing features for {len(wanted_set - seen)} documents: {sorted(wanted_set - seen)[:10]}'
        labels[split] = totals
        sources[split] = {'features': [{'name': Path(p).name, 'bytes': Path(p).stat().st_size, 'sha256': digest(p)} for p in features[split]],
                          'adjacency': {'name': f'{split}.npz', 'bytes': (adjacency_root / f'{split}.npz').stat().st_size,
                                        'sha256': digest(adjacency_root / f'{split}.npz')}}
        print(f'{split} DONE: {len(seen):,} docs, labels={totals}', flush=True)
    pool.shutdown()
    if args.limit:
        print('SMOKE TEST OK; no bundle files finalized')
        return

    shutil.copy2(OLD_BUNDLE / 'parent_config.json', out / 'parent_config.json')
    shutil.copy2(OLD_BUNDLE / 'train_gcn.source.ipynb', out / 'train_gcn.source.ipynb')  # frozen E019/E022 training cells
    excluded = (ROOT / 'data/liputan6/adjacency_matrices/train_missing_documents.txt').read_text().split()
    coverage = {'bundle': out.name, 'train_documents': len(manifest['train']), 'dev_documents': len(manifest['dev']),
                'test_documents': len(manifest['test']), 'selection': manifest['selection'],
                'train_documents_without_bundle_record': excluded,
                'exclusion_reason': 'incomplete AMR graphs (parser failures) or SMATCH scores above 1; see adjacency audit',
                'features': 'Lina SBERT MPNet 768-d', 'oracle': settings}
    save_json(out / 'coverage_report.json', coverage)
    files = {name: {'bytes': (out / name).stat().st_size, 'sha256': digest(out / name)} for name in BUNDLE_FILES}
    report = {'bundle': out.name, 'parts': parts, 'files': files,
              'split_manifest_sha256': hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
              'labels': labels, 'train_labels': labels.get('train'), 'sources': sources, 'coverage': coverage,
              'shard_order': 'feature-file order; order documents by split_manifest.json',
              'test_used_for_training': False}
    save_json(out / 'bundle_manifest.json', report)
    print('BUNDLE READY', json.dumps({'parts': len(parts), 'labels': labels}), flush=True)


if __name__ == '__main__':
    main()
