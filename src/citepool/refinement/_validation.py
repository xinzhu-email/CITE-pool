"""Two-fold validation against fixed sibling pseudo-labels."""

import numpy as np
import scanpy as sc

from ..classifier import local_fit, transform
from ._split import route, scale


def node_hvgs(data):
    """Singleton batches have no sample variance but still receive predictions."""
    _, codes, n = np.unique(
        data.obs["batch"].to_numpy(str), return_inverse=True, return_counts=True
    )
    usable = n[codes.reshape(-1)] > 1
    singletons = int((~usable).sum())
    if data.n_vars <= 500:
        return np.ones(data.n_vars, dtype=bool), singletons

    # Constant batches have no within-batch dispersion for Scanpy to rank.
    # Check sparse row lengths first to avoid copying typical count matrices.
    lengths = np.diff(data.X.indptr)
    for code in np.flatnonzero(n > 1):
        ix = np.flatnonzero(codes.reshape(-1) == code)
        if np.ptp(lengths[ix]):
            continue
        matrix = data.X[ix]
        matrix.sort_indices()
        if all((v.reshape(len(ix), -1) == v[:lengths[ix[0]]]).all()
               for v in (matrix.indices, matrix.data)):
            usable[ix] = False
    if not usable.any():
        return np.zeros(data.n_vars, dtype=bool), singletons
    selection = data if usable.all() else data[usable].copy()
    sc.pp.highly_variable_genes(selection, batch_key="batch", n_top_genes=500)
    return selection.var.highly_variable.to_numpy(), singletons


def folds(ids, batch, labels, seed=2026):
    """Split each batch and supervision stratum, balancing odd-sized strata."""
    rng = np.random.default_rng(seed)
    result = np.full(len(labels), -1, dtype=np.int8)
    for side in (0, 1, -1):
        offset = 0
        for name in np.unique(batch):
            idx = np.flatnonzero((batch == name) & (labels == side))
            idx = idx[np.argsort(ids[idx])]
            rng.shuffle(idx)
            result[idx] = (offset + np.arange(len(idx))) % 2
            offset = (offset + len(idx)) % 2
    return result


def _fold_features(data, ix, train, genes, counts):
    """Select local genes and estimate both sets of scales on the training fold."""
    mask, _ = node_hvgs(data[ix[train]].copy())
    u = data[ix, mask].X.toarray().astype("float64")
    local = ((u - u[train].mean(0)) / scale(u[train])).astype("float32")
    extras = ~np.isin(genes, data.var_names[mask])
    global_counts = counts[ix]
    train_x, mu, sd = transform(global_counts[train])
    n = local.shape[1]
    x = np.empty((len(ix), n + extras.sum()), dtype=np.float32)
    x[:, :n] = local
    x[train, n:] = train_x[:, extras]
    x[~train, n:] = transform(global_counts[~train], mean=mu, std=sd)[0][:, extras]
    return x


def validate(data, ix, labels, eligible, genes, counts, *, device, seed):
    """Return the two pooled held-out recalls and per-fold counts."""
    ids = data.obs_names.to_numpy(str)[ix]
    batch = data.obs["batch"].to_numpy(str)[ix]
    fold = folds(ids, batch, labels, seed)
    predicted = np.full(len(ix), -1, dtype=np.int8)
    rows = []
    for k in (0, 1):
        test = fold == k
        train = ~test
        masked = np.where(train, labels, -1)
        x = _fold_features(data, ix, train, genes, counts)
        # Validation heads must not inherit the full-data PCA direction.
        weights = np.zeros((2, x.shape[1]), dtype=np.float32)
        logits = local_fit(
            x, batch, masked, weights, eligible=train & eligible, device=device, seed=seed
        )
        del x
        child, _, _, votes = route(logits, batch, masked, train=train, seed=seed)
        predicted[test] = child[test]
        for side in (0, 1):
            target = test & (labels == side)
            correct = (predicted[target] == side).sum()
            rows.append(dict(fold=k, side=side, train=(masked == side).sum(),
                             test=target.sum(), correct=correct,
                             recall=correct / target.sum(), support=votes))
    return [(predicted[labels == k] == k).mean() for k in (0, 1)], rows
