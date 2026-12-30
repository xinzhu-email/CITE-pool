"""Conditional alignment and pooled-class separation on sigmoid marker vectors."""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class MMDConfig:
    bandwidths: tuple = (0.25, 0.5, 1.0)
    align: float = 10.0
    separate: float = 10.0
    draws: int = 8


def kernel(x, y, bandwidths):
    """Equal-weight mixture of Gaussian kernels in the full marker space."""
    sq = (x.square().sum(1)[:, None] + y.square().sum(1)[None, :] - 2 * (x @ y.T)).clamp_min(0)
    return sum(torch.exp((-0.5 / (s * s)) * sq) for s in bandwidths) / len(bandwidths)


def contrasts(y, batch):
    """Group coefficients for averaging the two kinds of squared MMD.

    Each row of y is one-hot for a known leaf or all zeros for an unresolved
    cell. Each group is a nonempty (leaf, batch) stratum. A contrast v has
    squared MMD v.T @ K @ v for the Gram matrix of group mean embeddings.
    """
    if not np.isin(y, [0, 1]).all() or (y.sum(1) > 1).any():
        raise ValueError("Expected one-hot terminal labels or an unknown row")
    cells, ids = np.where(y == 1)
    if not len(cells):
        raise ValueError("MMD requires terminal supervision")
    groups, inv = np.unique(
        np.stack((ids, np.asarray(batch)[cells]), axis=1), axis=0, return_inverse=True
    )
    inv = inv.reshape(-1)
    counts = np.bincount(inv)
    ordered = cells[np.argsort(inv, kind="stable")]
    g = len(groups)
    same = np.zeros((g, g))
    pools = []
    supported = 0
    n_pairs = 0
    for label in np.unique(groups[:, 0]):
        here = groups[:, 0] == label
        # A true pool across batches, proportional to observed cell counts.
        p = counts * here
        pools.append(p / p.sum())
        members = np.flatnonzero(here & (counts >= 2))
        h = len(members)
        if h >= 2:
            # Average (e_i-e_j)(e_i-e_j)^T across all unordered batch pairs.
            same[np.ix_(members, members)] = 2 * (np.eye(h) - 1.0 / h) / (h - 1)
            supported += 1
            n_pairs += h * (h - 1) // 2
    same /= max(supported, 1)
    pools = np.stack(pools)
    n = len(pools)
    diff = np.zeros_like(same)
    if n >= 2:
        centered = pools - pools.mean(0)
        diff = 2 * (centered.T @ centered) / (n - 1)
    info = dict(
        n_classes=n, n_aligned=supported, n_batch_pairs=n_pairs, n_class_pairs=n * (n - 1) // 2
    )
    return ordered, counts, groups, np.stack([same, diff]), info


class MarkerMMD:
    """Stochastic estimates of the empirical MMD² objectives within one training fold."""

    def __init__(self, y, batch, device, seed, config):
        self.config = config
        ordered, counts, _, coeff, self.info = contrasts(y, batch)
        self.index = torch.as_tensor(ordered, dtype=torch.long, device=device)
        self.start = torch.as_tensor(counts.cumsum() - counts, device=device)
        self.count = torch.as_tensor(counts, dtype=torch.float32, device=device)
        self.coeff = torch.as_tensor(coeff, dtype=torch.float32, device=device)
        self.generator = torch.Generator(device=device).manual_seed(seed + 41771)

    def sample(self):
        # Independent left/right draws within every group avoid a matched
        # self-kernel on the diagonal. E[K_gh] is the full empirical group mean.
        u = torch.rand(
            (2, len(self.count), self.config.draws),
            device=self.index.device,
            generator=self.generator,
        )
        offset = (u * self.count[None, :, None]).long()
        return self.index[(self.start[None, :, None] + offset).flatten()]

    def terms(self, scores):
        g, s = len(self.count), self.config.draws
        left, right = scores.chunk(2, dim=0)
        gram = kernel(left, right, self.config.bandwidths).reshape(g, s, g, s).mean((1, 3))
        return (gram[None, :, :] * self.coeff).sum((1, 2)).unbind()

    def penalty(self, scores):
        within, between = self.terms(scores)
        # A Gaussian kernel is bounded by one, so population MMD² is at most two.
        return self.config.align * within + self.config.separate * (2.0 - between)
