"""Pinned official REMATCH motif extraction, with explicit no-VerbAtlas variant."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import penman
from penman.models.noop import NoOpModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/liputan6
import project_layout  # noqa: E402
project_layout.add_script_dirs()

from lock_training_dataset import digest

REVISION = '843a09b49e97c3cdd29fac0d66dd02d691cee4e2'
EXPECTED = {
    'rematch.py': '2c042c2d0def07bac528640432f0de0f937c75b7f760aa19f061f3de1dc088e0',
    'amr.py': '5e7b6d619a26eb1196792dc5d4744e73f533f6d855fe1f6bf7bd88d26d277953',
}
DEFAULT_SOURCE = Path(__file__).resolve().parents[3] / 'artifacts/third-party-references/rematch-843a09b'
POLICY = {
    'method': 'REMATCH without VerbAtlas',
    'kernel': 'Jaccard similarity of unique attribute, instance, and relation motifs',
    'verbatlas': False,
    'concepts': 'original AMR concept labels; upstream lowercase and trailing underscore normalization retained',
    'attributes': 'all source attributes retained, including wiki; upstream synthetic top filtering retained',
    'roles': 'official upstream parser canonicalization, including inverse roles and mod/domain',
    'parser': 'PENMAN NoOp validation followed by official REMATCH AMR parser',
    'normalization': 'official REMATCH literal/label normalization unchanged',
    'multiplicity': 'set semantics, as upstream; repeated motifs collapse',
    'diagonal': 'zero after scoring, for existing GCN adjacency convention',
    'storage': 'split NPZ, numeric document-ID keys, dense float32 sentence matrices',
}


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Rematch:
    def __init__(self, source=DEFAULT_SOURCE):
        self.source = Path(source)
        for name, expected in EXPECTED.items():
            if digest(self.source / name) != expected:
                raise ValueError(f'Pinned REMATCH source mismatch: {name}')
        parser = load_module(self.source / 'amr.py', '_official_rematch_amr')
        # The official scorer imports its sibling as "amr". Bind it only while
        # importing, avoiding changes to other AMR packages in this process.
        previous = sys.modules.get('amr')
        try:
            sys.modules['amr'] = parser
            self.upstream = load_module(self.source / 'rematch.py', '_official_rematch')
        finally:
            if previous is None:
                sys.modules.pop('amr', None)
            else:
                sys.modules['amr'] = previous

    def motifs(self, graph):
        # Avoid metadata and retain the original directed triples and literals.
        clean = penman.Graph(graph.triples, top=graph.top)
        text = penman.encode(clean, model=NoOpModel(), indent=None)
        parsed = self.upstream.amr.AMR.parse_AMR_line(text)
        if parsed is None:
            raise ValueError('Official REMATCH parser rejected a selected AMR')
        instances, attributes, relations = parsed.get_triples()
        if not instances:
            raise ValueError('Empty REMATCH AMR')
        # pb only identifies an unused variable in upstream relation extraction.
        # Passing an empty pb2va mapping is the explicit no-VerbAtlas ablation.
        motifs = set(self.upstream.generate_amr_motifs(attributes, instances, relations, set(), {}))
        if not motifs:
            raise ValueError('Empty REMATCH motif set')
        return motifs

    def adjacency(self, graphs):
        if not graphs:
            raise ValueError('Expected at least one sentence AMR')
        features = [self.motifs(g) for g in graphs]
        matrix = np.zeros((len(features), len(features)), dtype=np.float32)
        for i, first in enumerate(features):
            for j in range(i + 1, len(features)):
                overlap = len(first & features[j])
                score = overlap / (len(first) + len(features[j]) - overlap)
                matrix[i, j] = matrix[j, i] = score
        return matrix
