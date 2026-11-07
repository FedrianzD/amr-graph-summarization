"""Build REMATCH adjacency without VerbAtlas for the exact locked cohort."""
import argparse
import os
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/liputan6
import project_layout  # noqa: E402
project_layout.add_script_dirs()

from build_wlk_adjacency import DATA, build
from lock_training_dataset import DEFAULT_LOCK
from rematch_metric import DEFAULT_SOURCE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock-dir', type=Path, default=DEFAULT_LOCK)
    parser.add_argument('--database-root', type=Path, default=DATA / 'amr_graphs/sqlite')
    parser.add_argument('--source-root', type=Path, default=DATA / 'source/Liputan6/liputan6/liputan6_data/canonical')
    parser.add_argument('--output', type=Path, default=DATA / 'adjacency_matrices_rematch_no_verbatlas')
    parser.add_argument('--rematch-source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument('--splits', nargs='+', choices=('train', 'dev', 'test'), default=['train', 'dev', 'test'])
    args = parser.parse_args()
    args.iterations = 0  # Common builder validation; REMATCH has no WL iterations.
    if len(args.splits) != len(set(args.splits)):
        parser.error('Duplicate splits')
    build(args, metric='rematch-no-verbatlas')


if __name__ == '__main__':
    main()
