"""Post-fit, per-batch calibration of frozen linear pseudo-markers.

Only heads without positive supervision in the current batch are adjusted.
Other batches act as frozen reference distributions.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch


@dataclass(frozen=True)
class Calibration:
    min_cells: int = 8
    min_margin: float = float(np.log(3.0))
    width: tuple = (0.25, 0.5, 1.0)
    grid: int = 128
    max_gain_change: float = 0.25
    max_shift: float = 2.0
    penalty: float = 0.001
    steps: int = 80


def anchors(scores, cfg, allowed=None):
    """Fixed pre-adaptation decisions. Never choose an alternate winner by masking."""
    winners = scores.argmax(1)
    top = scores[np.arange(len(scores)), winners]
    second = np.partition(scores, -2, axis=1)[:, -2]
    keep = (top > 0.0) & (top - second >= cfg.min_margin)
    if allowed is not None:
        keep &= allowed[np.arange(len(scores)), winners]
    return np.where(keep, winners, -1)


def quantiles(groups, n):
    """Mid-quantiles of the equal-batch mixture, irrespective of batch sizes."""
    z = np.concatenate(groups)
    weights = np.concatenate([np.full(len(g), 1.0 / len(g)) for g in groups])
    ix = z.argsort(kind="stable")
    cdf = weights[ix].cumsum()
    positions = (np.arange(n) + 0.5) * cdf[-1] / n
    return z[ix[np.searchsorted(cdf, positions)]]


def terms(ref, y, batches, support, query, heads, cfg, allowed=None):
    if (
        ref.ndim != 2
        or query.ndim != 2
        or ref.shape[1] != query.shape[1]
        or ref.shape[1] < 2
        or not len(query)
        or len(y) != len(ref)
        or len(batches) != len(ref)
        or support.shape[1] != ref.shape[1]
        or np.any(batches < 0)
        or np.any(batches >= len(support))
        or not np.isfinite(ref).all()
        or not np.isfinite(query).all()
    ):
        raise ValueError("Invalid reference or query")
    if allowed is not None and allowed.shape != query.shape:
        raise ValueError("Misaligned candidate mask")
    # Symmetric confidence selection avoids matching only the high tail of
    # the target to an untruncated source. Unresolved references never anchor.
    r = anchors(ref, cfg)
    r = np.where((y >= 0) & (r == y), r, -1)
    q = anchors(query, cfg, allowed)
    rows = []
    diagnostics = []
    for j in heads:
        available = np.flatnonzero(support[:, j])
        groups = {}
        for c in range(query.shape[1]):
            target = query[q == c, j]
            if len(target) < cfg.min_cells:
                continue
            mask = r == c
            chunks = [ref[mask & (batches == b), j] for b in available]
            chunks = [a for a in chunks if len(a) >= cfg.min_cells]
            if chunks:
                groups[c] = (quantiles(chunks, cfg.grid), quantiles([target], cfg.grid))
        info = dict(
            index=int(j), n_pos=int((q == j).sum()), n_neg_groups=0, status="unchanged"
        )
        neg = [c for c in groups if c != j]
        info["n_neg_groups"] = len(neg)
        if neg:
            if j in groups:
                rows.append((j, 0.5, *groups[j]))
                info["status"] = "both"
            else:
                # Without positive anchors, only a downward shift is allowed.
                info["status"] = "negative_only"
            mass = 0.5 if j in groups else 1.0
            for c in neg:
                rows.append((j, mass / len(neg), *groups[c]))
        diagnostics.append(info)
    return rows, diagnostics


def mean_kernel(x, y, widths):
    sq = (x[:, :, None] - y[:, None, :]).square()
    return sum(torch.exp(-0.5 / (s * s) * sq).mean((1, 2)) for s in widths) / len(widths)


def calibrate(
    ref,
    y,
    batches,
    support,
    query,
    *,
    heads=None,
    allowed=None,
    cfg=Calibration(),
    device="cpu"
):
    """Learn gain and shift on calibration cells only. Returns a row per head."""
    k = query.shape[1]
    heads = np.arange(k) if heads is None else np.asarray(heads, dtype=int)
    if np.any(heads < 0) or np.any(heads >= k) or len(np.unique(heads)) != len(heads):
        raise ValueError("Invalid heads")
    rows, info = terms(ref, y, batches, support, query, heads, cfg, allowed)
    result = pd.DataFrame(
        dict(
            gain=np.ones(k),
            shift=np.zeros(k),
            status="unchanged",
            n_pos=np.zeros(k, int),
            n_neg_groups=np.zeros(k, int),
        )
    )
    for d in info:
        for key in ("n_pos", "n_neg_groups", "status"):
            result.loc[d["index"], key] = d[key]
    if not rows:
        return result
    index, weights, a, b = zip(*rows)
    ix = torch.as_tensor(index, device=device)
    w = torch.as_tensor(weights, dtype=torch.float32, device=device)
    src = torch.as_tensor(np.stack(a), dtype=torch.float32, device=device).sigmoid()
    tar = torch.as_tensor(np.stack(b), dtype=torch.float32, device=device)
    fixed = mean_kernel(src, src, cfg.width)
    start = torch.zeros((k, 2), dtype=torch.float32, device=device)
    t = start.clone().requires_grad_()
    opt = torch.optim.Adam([t], lr=0.05)
    neg = torch.as_tensor(result.status.eq("negative_only").values, device=device)
    best = torch.full((k,), torch.inf, device=device)
    chosen = torch.zeros_like(t)
    for step in range(cfg.steps + 1):
        q = (
            (1 + cfg.max_gain_change * t[ix, 0, None]) * tar + cfg.max_shift * t[ix, 1, None]
        ).sigmoid()
        m = fixed + mean_kernel(q, q, cfg.width) - 2 * mean_kernel(src, q, cfg.width)
        cost = (cfg.penalty * t.square().sum(1)).index_add(0, ix, w * m)
        with torch.no_grad():
            chosen = torch.where((cost < best)[:, None], t, chosen)
            best = torch.minimum(best, cost)
        if step == cfg.steps:
            break
        opt.zero_grad(set_to_none=True)
        cost.sum().backward()
        opt.step()
        with torch.no_grad():
            t.clamp_(-1.0, 1.0)
            t[neg, 0] = start[neg, 0]
            t[neg, 1] = torch.minimum(t[neg, 1], start[neg, 1])
    if not torch.isfinite(best).all():
        raise FloatingPointError("Non-finite calibration loss")
    active = result.status.ne("unchanged").values
    slope = active & ~result.status.eq("negative_only").values
    result.loc[slope, "gain"] = (
        1.0 + cfg.max_gain_change * chosen[:, 0].cpu().numpy().astype(float)[slope]
    )
    result.loc[active, "shift"] = (
        cfg.max_shift * chosen[:, 1].cpu().numpy().astype(float)[active]
    )
    return result
