"""Verify strict threshold, unchanged weights, zero pairs, and degenerate documents."""
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts/liputan6'))
from smatch_adaptive import threshold_smatch

a = torch.tensor([[1., 0., .2], [0., 1., .8], [.2, .8, 1.]])
out, detail = threshold_smatch(a)
pairs = torch.tensor([0., .2, .8])
assert abs(detail['threshold'] - float(pairs.mean() + pairs.std(correction=0))) < 1e-7
assert out[1, 2] == out[2, 1] == a[1, 2]
assert out.count_nonzero() == 2 and out.diag().count_nonzero() == 0
for n in (1, 2, 3):
    out, detail = threshold_smatch(torch.full((n, n), .5))
    assert out.count_nonzero() == 0, 'Strict > must reject scores equal to threshold'
    assert torch.isfinite(out).all()
bad = a.clone(); bad[0, 1] = .3
try:
    threshold_smatch(bad)
except ValueError:
    pass
else:
    raise AssertionError('Asymmetric matrix accepted')
print('PASS: mean + population SD, zeros included, diagonal excluded, strict >, original weights retained, short/constant documents')
