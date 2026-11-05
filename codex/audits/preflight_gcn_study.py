"""Verify GPU feasibility on real largest-document and 16-document batches before launch."""
import copy
import gc
import json
from pathlib import Path
import time

import torch
from torch_geometric.data import Batch, Data
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts/liputan6'))
import gcn_study_variants as variants
import run_gcn_study as queue


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for registered GPU feasibility check')
    started = time.monotonic()
    scope = queue.model_scope()
    config = queue.read(queue.REFERENCE / 'config.json')
    report = queue.read(queue.BUNDLE / 'bundle_manifest.json')
    ordered_ids = queue.read(queue.BUNDLE / 'split_manifest.json')['train']
    representative_ids = set(ordered_ids[:16])
    representative_by_id, largest, seen = {}, None, []
    for part in report['parts']:
        if part['split'] != 'train':
            continue
        path = queue.BUNDLE / part['name']
        assert path.stat().st_size == part['bytes'] and queue.digest(path) == part['sha256']
        rows = torch.load(path, map_location='cpu', weights_only=True)
        assert len(rows) == part['documents']
        for row in rows:
            seen.append(row['id'])
            if row['id'] in representative_ids:
                representative_by_id[row['id']] = row
            if largest is None or len(row['sentences']) > len(largest['sentences']):
                largest = row
        del rows
        print(f'GPU PREFLIGHT scan {part["name"]}: {len(seen):,} documents', flush=True)
    # Bundle shards need not be in manifest order; the production loader restores it.
    assert len(seen) == len(set(seen)) == len(ordered_ids) and set(seen) == set(ordered_ids)
    representative = [representative_by_id[doc_id] for doc_id in ordered_ids[:16]]

    def graph(row, sparse):
        n = len(row['sentences'])
        a = variants.top3_union(row['adjacency']) if sparse else row['adjacency']
        edge = a.nonzero().T.contiguous()
        y = torch.zeros(n)
        y[row['gold']] = 1
        return Data(x=torch.cat([row['embeddings'], scope['make_position_encoding'](n, 16)], -1),
                    edge_index=edge, edge_weight=a[edge[0], edge[1]], y=y)

    outcomes = {}
    for experiment in variants.CANDIDATES:
        candidate = copy.deepcopy(config)
        policy = variants.settings(experiment)
        candidate['study'] = policy
        candidate['model'].update(hidden=policy['hidden'], dropout=policy['dropout'])
        variants.install_model(scope)
        model = scope['model_from_config'](candidate).to('cuda')
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=policy['weight_decay'])
        results = []
        for name, rows in [('largest_document', [largest]), ('representative_batch16', representative),
                           ('largest_plus_15_documents', [largest] + representative[:15])]:
            data = Batch.from_data_list([graph(row, policy['graph']['method'] == 'top3-union') for row in rows]).to('cuda')
            torch.cuda.reset_peak_memory_stats()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            total, _, _ = variants.loss_components(model(data), data.y, data.ptr,
                torch.tensor(1227233 / 215681, device='cuda'), policy['loss'])
            assert torch.isfinite(total)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize()
            model.eval()
            with torch.no_grad():
                assert torch.isfinite(model(data)).all()
            results.append({'case': name, 'documents': len(rows), 'nodes': data.num_nodes,
                            'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                            'peak_reserved_bytes': torch.cuda.max_memory_reserved()})
            del data
        outcomes[experiment] = {'parameters': sum(p.numel() for p in model.parameters()), 'cases': results}
        assert outcomes[experiment]['parameters'] == variants.parameter_count(candidate)
        del model, optimizer, total
        gc.collect()
        torch.cuda.empty_cache()
        print(f'GPU PREFLIGHT PASS {experiment}', flush=True)
    output = queue.ROOT / 'artifacts/E030/history/source'
    output.mkdir(parents=True, exist_ok=True)
    queue.write(output / 'gpu_preflight.json', {'status': 'passed', 'device': torch.cuda.get_device_name(),
        'elapsed_seconds': time.monotonic() - started, 'train_documents_scanned': len(seen),
        'largest_document_id': largest['id'], 'largest_document_sentences': len(largest['sentences']),
        'bundle_manifest_sha256': queue.digest(queue.BUNDLE / 'bundle_manifest.json'),
        'variants_sha256': queue.digest(Path(variants.__file__)), 'outcomes': outcomes})


if __name__ == '__main__':
    main()
