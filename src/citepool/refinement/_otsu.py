"""Optimize a shared RNA projection by soft between-class variance."""

from dataclasses import dataclass

import numpy as np
import torch

SLOPE = 5.0
STEPS = 50
LEARNING_RATE = 0.001


@dataclass
class Rotation:
    direction: np.ndarray
    start: float
    end: float
    cosine: float


def _standardize(scores, batch, sizes):
    """Standardize within each contributing batch using population variance."""
    mean = torch.zeros_like(sizes).index_add(0, batch, scores) / sizes
    centered = scores - mean[batch]
    var = torch.zeros_like(sizes).index_add(0, batch, centered.square()) / sizes
    return centered * torch.rsqrt(var[batch] + 1e-12)


def _loss(z, batch, sizes, thresholds):
    """Average soft Otsu loss with one vote per batch."""
    p = torch.sigmoid(SLOPE * (z - thresholds[batch]))
    q = 1.0 - p
    mass = torch.zeros_like(sizes).index_add(0, batch, p)
    other = torch.zeros_like(sizes).index_add(0, batch, q)
    high = torch.zeros_like(sizes).index_add(0, batch, p * z) / mass.clamp_min(1e-12)
    low = torch.zeros_like(sizes).index_add(0, batch, q * z) / other.clamp_min(1e-12)
    between = (mass / sizes) * (other / sizes) * (high - low).square()
    return 1.0 - between.mean()


@torch.enable_grad()
def rotate(x, batch, labels, loading):
    """Start at the PCA loading and the midpoints of the GMM groups.

    x uses the source batch's gene scaling. The same gene direction is used
    across batches. Only GMM-supported cells take part in the optimization.
    """
    use = labels >= 0
    features = torch.as_tensor(x[use], dtype=torch.float64)
    _, codes, counts = np.unique(batch[use], return_inverse=True, return_counts=True)
    b = torch.as_tensor(codes.reshape(-1), dtype=torch.long)
    sizes = torch.as_tensor(counts, dtype=features.dtype)
    start = torch.as_tensor(loading, dtype=features.dtype)
    start = start / start.norm()
    z = _standardize(features @ start, b, sizes)
    groups = 2 * b + torch.as_tensor(labels[use], dtype=torch.long)
    n = torch.bincount(groups, minlength=2 * len(sizes))
    if not len(sizes) or (n == 0).any():
        raise ValueError("Each Otsu batch needs two initial GMM groups")
    means = z.new_zeros(len(n)).index_add(0, groups, z) / n
    thresholds = means.reshape(-1, 2).mean(1).requires_grad_()
    direction = start.clone().requires_grad_()
    optimizer = torch.optim.Adam([direction, thresholds], lr=LEARNING_RATE)
    best_loss = float("inf")
    for step in range(STEPS + 1):
        unit = direction / direction.norm().clamp_min(1e-12)
        z = _standardize(features @ unit, b, sizes)
        loss = _loss(z, b, sizes, thresholds)
        value = loss.item()
        if not np.isfinite(value):
            raise FloatingPointError("Non-finite soft Otsu loss")
        if step == 0:
            initial = value
        if value < best_loss:
            best_loss = value
            best = unit.detach().clone()
        if step == STEPS:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    # A direction and its negative describe the same partition.
    if best.dot(start) < 0:
        best.neg_()
    return Rotation(best.numpy(), initial, best_loss, best.dot(start).item())
