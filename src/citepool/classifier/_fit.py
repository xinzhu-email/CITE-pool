"""Fitting for global and local RNA identity heads."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ._model import StagedIdentity, balanced_weights
from ._mmd import MarkerMMD, MMDConfig
from ._calibration import calibrate
from ._features import select, transform
from ._targets import protein_targets


def _train(x, batch, y, weights, n_batches, seed, w_init):
    n, k = y.shape
    support = np.stack([y[batch == b].any(0) for b in range(n_batches)])
    model = StagedIdentity(x.shape[1], support).to(x.device)
    if w_init is not None:
        if w_init.shape != (k, x.shape[1]):
            raise ValueError("Expected a classifier weight row for each identity")
        with torch.no_grad():
            model.linear.weight.copy_(torch.as_tensor(w_init, device=x.device))
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    generator = torch.Generator(device=x.device).manual_seed(seed)
    w = torch.as_tensor(balanced_weights(y, weights[:, None, :]), device=x.device)
    matching = MarkerMMD(y, batch, x.device, seed, MMDConfig())
    b = torch.as_tensor(batch, device=x.device)
    y = torch.as_tensor(y, device=x.device)
    for epoch in range(50):
        if epoch == 25:
            model.unfreeze()
        for ix in torch.randperm(n, device=x.device, generator=generator).split(1024):
            z = model(x[ix], b[ix]).view(-1, 1, k)
            bce = F.binary_cross_entropy_with_logits(z, y[ix, None, :], reduction="none")
            loss = (
                50.0 * (bce * w[ix]).sum((1, 2)).mean()
                + 0.001 * model.linear.weight.abs().sum() / k
            )
            if epoch >= 25:
                loss = loss + 0.001 * model.delta_w.abs().sum() / model.support.sum()
            extra = matching.sample()
            scores = model(x[extra], b[extra]).sigmoid()
            loss = loss + matching.penalty(scores)
            opt.zero_grad(set_to_none=True)
            group = (
                model.linear.weight.square() + model.delta_w.square().sum(0) + 1e-16
            ).sqrt()
            loss = loss + 0.01 * group.sum() / k
            loss.backward()
            opt.step()
    if not torch.isfinite(loss).item():
        raise FloatingPointError("Non-finite classifier loss")
    return model.eval()


@torch.no_grad()
def _predict(model, x, b):
    return (
        torch.cat(
            [
                model(x[i : i + 4096], torch.as_tensor(b[i : i + 4096], device=x.device))
                for i in range(0, len(b), 4096)
            ]
        )
        .cpu()
        .numpy()
    )


def _fit(x, batch, y, weights, device, seed, allowed, eligible, w_init):
    device = torch.device(device)
    if x.ndim != 2 or len(x) != len(batch) or not x.shape[1]:
        raise ValueError(
            "Expected a nonempty cells-by-genes representation with one batch per cell"
        )

    names, b = np.unique(np.asarray(batch), return_inverse=True)
    b = b.reshape(-1)
    keep = np.ones(len(b), dtype=bool) if eligible is None else np.asarray(eligible, bool)
    if keep.shape != (len(b),) or not keep.any():
        raise ValueError("Expected a non-empty mask of eligible parent cells")
    xt = torch.as_tensor(x, dtype=torch.float32, device=device)
    y = np.asarray(y, np.float32)[keep]
    weights = np.asarray(weights, np.float32)[keep]
    train = xt if keep.all() else xt[torch.as_tensor(keep, device=device)]
    # Isolate initialization and precision settings from the calling application.
    precision = torch.get_float32_matmul_precision()
    threads = torch.get_num_threads()
    try:
        if device.type == "cpu" and threads != 1:
            torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        # All random draws on the device use explicit generators. The nn.Linear
        # constructor uses the default CPU generator before its weights are reset.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            return _fit_heads(
                xt, train, b, keep, y, weights, len(names), seed, w_init, allowed
            )
    finally:
        torch.set_float32_matmul_precision(precision)
        if torch.get_num_threads() != threads:
            torch.set_num_threads(threads)


def _fit_heads(xt, train, b, keep, y, weights, n_batches, seed, w_init, allowed):
    device = xt.device
    model = _train(train, b[keep], y, weights, n_batches, seed, w_init)
    support = model.support.cpu().numpy()
    if not support.all():
        # Use only eligible training cells for calibration. Unsupported
        # batches retain the average correction from the available donors.
        z = _predict(model, train, b[keep])
        labels = np.where(y.any(1), y.argmax(1), -1)
        allowed = None if allowed is None else np.asarray(allowed, bool)[keep]
        for j in range(n_batches):
            query = b[keep] == j
            missing = np.flatnonzero(~support[j])
            if not len(missing) or not query.any():
                continue
            adj = calibrate(
                z[~query],
                labels[~query],
                b[keep][~query],
                support,
                z[query],
                heads=missing,
                device=device,
                allowed=None if allowed is None else allowed[query],
            )
            for field in ("gain", "shift"):
                getattr(model, field)[j].copy_(
                    torch.as_tensor(adj[field].values, device=device)
                )
    logits = _predict(model, xt, b)
    if not np.isfinite(logits).all():
        raise FloatingPointError("Non-finite classifier scores")
    return logits, model


def local_fit(
    x, batch, labels, w_init, eligible=None, *, seed=2026, device="cpu", return_model=False
):
    """Fit two sibling heads; -1 denotes no GMM supervision. Score all cells."""
    labels = np.asarray(labels)
    if labels.shape != (len(x),) or not np.isin(labels, [-1, 0, 1]).all():
        raise ValueError("Expected one label in {-1, 0, 1} per cell")
    y = (labels[:, None] == np.arange(2)).astype(np.float32)
    weights = np.repeat((labels >= 0)[:, None], 2, axis=1).astype(np.float32)
    logits, model = _fit(
        x, batch, y, weights, device, seed, None, eligible, np.asarray(w_init)
    )
    return (logits, model) if return_model else logits


def fit_root(a, taxonomy_dir, *, genes=None, n_genes=3000, seed=2026, device="cpu"):
    """Fit the shared RNA heads on raw counts and sparse protein supervision.

    Return the per-cell root names, logits, standardized RNA and a CPU checkpoint.
    Supply an ordered gene list for a preselected reference panel. Cells without
    a protein assignment stay in the RNA matrix and receive no direct label loss.
    """
    if not a.obs_names.is_unique or not a.var_names.is_unique:
        raise ValueError("Expected unique cell and RNA gene names")
    if "batch" not in a.obs or a.obs["batch"].isna().any():
        raise ValueError("Provide a nonmissing obs['batch'] for every cell")
    leaves, allowed, y, weights = protein_targets(a, Path(taxonomy_dir))
    if genes is None:
        genes = select(a, np.ones(a.n_obs, bool), n_genes)
    genes = np.asarray(genes, dtype=str)
    if (
        genes.ndim != 1
        or not len(genes)
        or len(set(genes)) != len(genes)
        or not np.isin(genes, a.var_names).all()
    ):
        raise ValueError("Expected a nonempty list of unique RNA genes present in the input")
    x, mu, sd = transform(a[:, genes].X)
    batch = a.obs.batch.to_numpy(str)
    logits, model = _fit(x, batch, y, weights, device, seed, allowed, None, None)
    roots = np.asarray(leaves)[logits.argmax(1)].astype(object)
    ck = dict(
        state=model.cpu().state_dict(),
        genes=genes.tolist(),
        leaves=leaves,
        batches=np.unique(batch).tolist(),
        mean=torch.from_numpy(mu),
        std=torch.from_numpy(sd),
    )
    return roots, logits, x, ck
