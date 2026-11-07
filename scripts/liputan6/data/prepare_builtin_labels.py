"""Freeze canonical extractive_summary labels for the existing train/dev cohort."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def builtin_indices(document):
    n = len(document['clean_article'])
    gold = document['extractive_summary']
    if not isinstance(gold, list) or any(type(i) is not int or i < 0 or i >= n for i in gold):
        raise ValueError('extractive_summary must contain valid zero-based integer sentence indices')
    if len(set(gold)) != len(gold):
        raise ValueError('Duplicate extractive_summary indices')
    return sorted(gold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    root = Path(__file__).resolve().parents[3]
    source = root / 'data/liputan6/source/Liputan6/liputan6/liputan6_data/canonical'
    manifest = json.loads((args.bundle / 'split_manifest.json').read_text())
    parent = json.loads((args.bundle / 'parent_config.json').read_text())
    packed = {'method': 'canonical-extractive_summary', 'index_base': 0, 'cap': None,
              'split_manifest_sha256': hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
              'splits': {}, 'statistics': {}}
    for split in ('train', 'dev'):
        rows, counts = {}, Counter()
        nodes = positive = 0
        for number, doc_id in enumerate(manifest[split], 1):
            path = source / split / f'{doc_id}.json'
            raw = path.read_bytes()
            document = json.loads(raw.decode('utf-8-sig'))
            gold = builtin_indices(document)
            sentences = [' '.join(tokens) for tokens in document['clean_article']]
            reference = ' '.join(' '.join(tokens) for tokens in document['clean_summary'])
            signature = hashlib.sha256(json.dumps({'sentences': sentences, 'reference': reference,
                'settings': parent['oracle']}, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
            rows[doc_id] = {'gold': gold, 'sentences': len(sentences), 'source_signature': signature,
                            'canonical_sha256': hashlib.sha256(raw).hexdigest()}
            counts[len(gold)] += 1
            nodes += len(sentences)
            positive += len(gold)
            if number % 5000 == 0:
                print(f'{split}: {number}/{len(manifest[split])}', flush=True)
        packed['splits'][split] = rows
        packed['statistics'][split] = {'documents': len(rows), 'nodes': nodes, 'positive': positive,
            'negative': nodes - positive, 'label_count_distribution': dict(counts)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(packed, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    print(json.dumps(packed['statistics'], indent=2), flush=True)


if __name__ == '__main__':
    main()
