"""Dataset-provided labels are used without silently truncating or coercing them."""
import importlib.util
from pathlib import Path

path = Path(__file__).resolve().parents[2] / 'scripts/liputan6/prepare_builtin_labels.py'
spec = importlib.util.spec_from_file_location('builtin_labels', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
document = {'clean_article': [['a'], ['b'], ['c'], ['d']], 'extractive_summary': [3, 0, 2]}
assert module.builtin_indices(document) == [0, 2, 3]
for invalid in ([True], [1.0], ['1'], [-1], [4], [1, 1]):
    document['extractive_summary'] = invalid
    try:
        module.builtin_indices(document)
    except ValueError:
        pass
    else:
        raise AssertionError(f'Accepted invalid labels: {invalid}')
document['extractive_summary'] = []
assert module.builtin_indices(document) == []
print('PASS: built-in indices preserved including >2 labels; invalid/duplicate indices rejected; empty labels retained')
