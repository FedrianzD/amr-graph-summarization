"""User-defined adaptive SMATCH: retain scores strictly above document mean + SD."""
import torch


def threshold_smatch(matrix):
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError('SMATCH matrix must be square')
    if not torch.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError('SMATCH scores must be finite and nonnegative')
    if not torch.allclose(matrix, matrix.t(), atol=1e-6, rtol=1e-5):
        raise ValueError('SMATCH matrix must be symmetric')
    n = matrix.shape[0]
    pairs = matrix[torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)]
    mean = pairs.mean().item() if pairs.numel() else 0.
    std = pairs.std(correction=0).item() if pairs.numel() else 0.
    threshold = mean + std
    filtered = torch.where(matrix > threshold, matrix, torch.zeros_like(matrix))
    filtered.fill_diagonal_(0.)
    return filtered, {'mean': mean, 'population_std': std, 'threshold': threshold,
                      'pairs': pairs.numel(), 'retained_directed_edges': int(filtered.count_nonzero())}
