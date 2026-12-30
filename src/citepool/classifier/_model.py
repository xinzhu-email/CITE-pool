"""Linear identity scores with a shared effect and batch-specific corrections."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class StagedIdentity(nn.Module):
    """One trainable gene-weight vector and intercept per supported batch and leaf."""

    def __init__(self, n_genes, support):
        super().__init__()
        self.register_buffer("support", torch.as_tensor(support, dtype=torch.bool))
        if not self.support.any(0).all():
            raise ValueError("Each class needs a positive training batch")
        self.linear = nn.Linear(n_genes, self.support.shape[1])
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        self.delta_w = nn.Parameter(
            torch.zeros(*self.support.shape, n_genes), requires_grad=False
        )
        self.delta_b = nn.Parameter(torch.zeros(*self.support.shape), requires_grad=False)
        self.register_buffer("use_deltas", torch.tensor(False))
        self.register_buffer("gain", torch.ones(*self.support.shape))
        self.register_buffer("shift", torch.zeros(*self.support.shape))

    def unfreeze(self):
        if self.delta_w.count_nonzero() or self.delta_b.count_nonzero():
            raise RuntimeError("Deltas changed during warm-up")
        self.delta_w.requires_grad_(True)
        self.delta_b.requires_grad_(True)
        self.use_deltas.fill_(True)

    def effective_deltas(self):
        # The missing batch never supplies gradients to a donor correction.
        def complete(delta, mask):
            mean = (delta * mask).sum(0) / mask.sum(0).clamp_min(1)
            return torch.where(mask, delta, mean.detach())

        return (
            complete(self.delta_w, self.support[:, :, None]),
            complete(self.delta_b, self.support),
        )

    def unseen(self, x):
        """Score a new batch with the mean of the supported corrections per leaf."""
        if self.training:
            raise RuntimeError("New-batch inference requires eval mode")
        if not self.use_deltas:
            return self.linear(x)
        n = self.support.sum(0)
        dw = (self.delta_w * self.support[:, :, None]).sum(0) / n[:, None]
        db = (self.delta_b * self.support).sum(0) / n
        return self.linear(x) + F.linear(x, dw, db)

    def inference(self, x, batch):
        """Batch code -1 explicitly denotes an unseen batch."""
        if self.training or (batch < -1).any() or (batch >= len(self.support)).any():
            raise ValueError("Invalid inference mode or batch code")
        unknown = batch == -1
        if not unknown.any():
            return self._known(x, batch)
        if unknown.all():
            return self.unseen(x)
        z = self.linear.weight.new_empty((len(x), self.linear.out_features))
        z[unknown] = self.unseen(x[unknown])
        z[~unknown] = self._known(x[~unknown], batch[~unknown])
        return z

    def forward(self, x, batch):
        if not self.training:
            return self.inference(x, batch)
        return self._known(x, batch)

    def _known(self, x, batch):
        shared = self.linear(x)
        # During training only supported batch/class pairs receive updates.
        # At inference the remaining pairs start at the per-leaf donor mean.
        if self.training:
            if not self.delta_w.requires_grad:
                return shared
            w = self.delta_w * self.support[:, :, None]
            b = self.delta_b * self.support
        else:
            if not self.use_deltas:
                return shared
            w, b = self.effective_deltas()
        # Project once onto the small table of heads, avoiding a per-cell
        # copy of the entire genes-by-leaves matrix.
        scores = F.linear(x, w.flatten(0, 1), b.flatten()).view(len(x), *b.shape)
        value = shared + scores[torch.arange(len(x), device=x.device), batch]
        return value if self.training else value * self.gain[batch] + self.shift[batch]


def balanced_weights(y, weights):
    """Use training-fold counts, with equal positive and negative mass per head.

    weights has shape (cells, variants, leaves) and contains the raw sibling
    multiplier. An unobserved pair has weight zero in both terms. The final
    batch mean estimates the mean over leaves of (positive BCE + negative BCE).
    """
    n, _, k = weights.shape
    if y.shape != (n, k) or not np.isin(y, [0, 1]).all() or (weights < 0).any():
        raise ValueError("Expected binary targets and nonnegative pair weights")
    pos = weights * y[:, None, :]
    neg = weights * (1.0 - y[:, None, :])
    p = pos.sum(axis=0, dtype=np.float64)
    q = neg.sum(axis=0, dtype=np.float64)
    if (p <= 0).any() or (q <= 0).any():
        raise ValueError("Each identity requires both signs in this training fold")
    w = ((n / k) * (pos / p + neg / q)).astype(np.float32)
    return w
