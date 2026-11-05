"""Verify an existing WLK/REMATCH bundle, including matrices and provenance."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/liputan6"))
from build_wlk_adjacency import DATA, digest, load_locked_train_ids, verify_archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DATA / "adjacency_matrices_wlk_h2")
    args = parser.parse_args()
    root = args.bundle
    report = json.loads((root / "build_report.json").read_text())
    manifest = json.loads((root / "split_manifest.json").read_text())
    load_locked_train_ids(manifest_path=root / "split_manifest.json")
    load_locked_train_ids(root)
    assert digest(root / "split_manifest.json") == report["manifest_sha256"]
    assert digest(root / "lock.json") == report["lock_sha256"]
    for name, expected in report["code_sha256"].items():
        assert digest(root / "source_snapshot" / name) == expected, name
    if report.get('metric') == 'rematch-no-verbatlas':
        assert report['policy']['verbatlas'] is False
        assert report['upstream']['verbatlas'] is False
        assert report['upstream']['mapping_file_loaded'] is False
        for name, expected in report['upstream']['files'].items():
            assert digest(root / 'source_snapshot/upstream' / name) == expected, name
    for split, receipt in report["splits"].items():
        assert digest(root / f"{split}.npz") == receipt["npz_sha256"], split
        inputs = root / f"{split}_inputs.jsonl"
        assert digest(inputs) == receipt["inputs_sha256"], split
        with inputs.open() as stream:
            records = [json.loads(line) for line in stream]
        assert len(records) == receipt["documents"]
        verify_archive(root / f"{split}.npz", manifest[split], records)
        print(f"VERIFIED {split}: {len(records):,} matrices", flush=True)


if __name__ == "__main__":
    main()
