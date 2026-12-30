"""Unlabelled query transfer using a frozen reference and pairwise GMM adaptation."""

from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import torch
from sklearn.mixture import GaussianMixture
from torch.nn import functional as F

from ._io import Data, IdentityRun, destination, rna_counts
from .classifier import transform
from .refinement import route

_MODES = {
    "zero": (None, False),
    "b90": (0.9, False),
    "b50": (0.5, False),
    "wb90": (0.9, True),
    "wb50": (0.5, True),
}


def _scores(ck, x):
    """Only the shared linear head is available in a new batch."""
    state = ck["state"]
    return F.linear(x, state["linear.weight"], state["linear.bias"]).numpy()


def _adapt(x, scores, high, low, mode, seed):
    """Fit a single offset to the score difference, then split it symmetrically."""
    cutoff, learn_w = _MODES[mode]
    candidate = np.isin(scores.argmax(1), [high, low])
    gap = scores[candidate, high].astype(float) - scores[candidate, low].astype(float)
    info = dict(candidates=len(gap), supervised=0, mode=mode, status="unchanged")
    if cutoff is None or len(gap) < 2 or np.ptp(gap) == 0:
        return scores, info, None
    model = GaussianMixture(2, random_state=seed).fit(gap[:, None])
    if not model.converged_ or np.ptp(model.means_) == 0:
        return scores, info, None
    posterior = model.predict_proba(gap[:, None])
    chosen = posterior.max(1) >= cutoff
    positive = posterior[chosen].argmax(1) == model.means_.argmax()
    if not positive.any() or positive.all():
        return scores, info, None
    pos = torch.from_numpy(positive)
    initial = torch.as_tensor(gap[chosen], dtype=torch.float32)
    selected = x[candidate][chosen]
    w = torch.zeros(x.shape[1], requires_grad=learn_w)
    b = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.Adam([w, b] if learn_w else [b], lr=0.001 if learn_w else 0.05)
    for _ in range(75):
        z = initial + b
        if learn_w:
            z = z + selected @ w
        loss = F.binary_cross_entropy_with_logits(z, pos.float(), reduction="none")
        balanced = 0.5 * (loss[pos].mean() + loss[~pos].mean())
        penalty = 0.001 * (w.square().sum() + b.square())
        optimizer.zero_grad(set_to_none=True)
        (balanced + penalty).backward()
        optimizer.step()
    w, b = w.detach(), b.detach()
    if not torch.isfinite(w).all() or not torch.isfinite(b):
        raise FloatingPointError("Non-finite pair correction")
    dw = torch.zeros((scores.shape[1], x.shape[1]))
    db = torch.zeros(scores.shape[1])
    dw[high], dw[low] = 0.5 * w, -0.5 * w
    db[high], db[low] = 0.5 * b, -0.5 * b
    info.update(
        status="adapted",
        supervised=int(chosen.sum()),
        delta_b=b.item(),
        delta_w_norm=w.norm().item(),
    )
    return scores.astype(float) + F.linear(x, dw, db).numpy(), info, dict(deltaW=dw, deltaB=db)


def transfer(
    identity: IdentityRun, query: Data, output_dir, *, pair=None, mode="wb90", seed=2026
) -> pd.DataFrame:
    """Predict one query batch from RNA, returning batch, root and pred by cell ID.

    Give a pair of root IDs to adapt just that contrast. With pair=None each
    retained RNA split is adapted locally. 'zero' skips corrections. 'b' and
    'wb' update the intercept alone or both weights and intercept. The suffix
    sets the minimum posterior in percent. If either component lacks eligible
    cells, the shared scores are retained. See adaptation.csv for each decision.
    """
    if mode not in _MODES:
        raise ValueError(f"Unknown mode. Choose from {list(_MODES)}")
    a = rna_counts(query)
    if a.obs.batch.nunique() != 1:
        raise ValueError("Transfer one query batch per call")
    batch = a.obs.batch.to_numpy(str)
    if not (identity.path / "root.pt").is_file():
        raise ValueError("Transfer requires a protein-trained reference")
    root = torch.load(identity.path / "root.pt", weights_only=True, map_location="cpu")
    names = list(root["leaves"])
    if pair is not None and (
        len(pair) != 2 or len(set(pair)) != 2 or not set(pair) <= set(names)
    ):
        raise ValueError(f"Choose two distinct reference heads from {names}")
    out = destination(output_dir)
    records = []
    corrections = {}

    def apply(node, xt, base, j, k):
        result, info, correction = _adapt(xt, base, j, k, mode, seed)
        records.append(dict(node=node, **info))
        if correction is not None:
            corrections[node] = correction
        return result

    x = transform(a[:, root["genes"]].X, root["mean"].numpy(), root["std"].numpy())[0]
    xt = torch.from_numpy(x)
    scores = _scores(root, xt)
    if pair is not None:
        scores = apply("root", xt, scores, names.index(pair[0]), names.index(pair[1]))
    roots = np.asarray(names)[scores.argmax(1)]
    pred = roots.astype(object)
    decisions = pd.read_csv(identity.path / "decisions.csv", dtype=str, keep_default_na=False)
    kept = decisions.loc[decisions.action.eq("keep"), "node"]
    if len(kept):
        sc.pp.normalize_total(a, target_sum=10000)
        sc.pp.log1p(a)
    for node in sorted(kept, key=lambda s: s.count(".")):
        ix = np.flatnonzero(pred == node)
        if not len(ix):
            continue
        if not node or Path(node).name != node:
            raise ValueError("Invalid tree node")
        ck = torch.load(identity.path / f"{node}.pt", weights_only=True, map_location="cpu")
        local = a[ix, ck["hvg"]].X.toarray().astype(float)
        local = (local - ck["mu"].numpy()) / ck["sd"].numpy()
        v = torch.from_numpy(
            np.concatenate(
                [local.astype("float32"), x[np.ix_(ix, ck["extras"].numpy())]], axis=1
            )
        )
        z = _scores(ck, v)
        if pair is None:
            z = apply(node, v, z, 1, 0)
        child = route(z, batch[ix], seed=seed)[0]
        pred[ix] = np.asarray(ck["leaves"])[child]
    calls = pd.DataFrame(dict(id=a.obs_names, batch=batch, root=roots, pred=pred)).set_index(
        "id"
    )
    calls.to_csv(out / "predictions.csv.gz")
    pd.DataFrame(
        records,
        columns=[
            "node",
            "mode",
            "status",
            "candidates",
            "supervised",
            "delta_b",
            "delta_w_norm",
        ],
    ).to_csv(out / "adaptation.csv", index=False)
    torch.save(corrections, out / "corrections.pt")
    return calls
