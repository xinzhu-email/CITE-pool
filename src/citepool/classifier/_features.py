"""Training-only RNA feature selection and scaling."""

import numpy as np
from scipy import sparse


def transform(counts, mean=None, std=None):
    """Normalize over the selected genes, log-transform and standardize each gene."""
    x = (
        counts.toarray().astype("float32")
        if sparse.issparse(counts)
        else np.asarray(counts).astype("float32")
    )
    if (mean is None) != (std is None):
        raise ValueError("Supply both mean and std, or fit both on the current matrix")
    if x.ndim != 2 or not x.size or not np.isfinite(x).all() or x.min() < 0:
        raise ValueError("Expected a nonempty matrix of finite nonnegative RNA counts")
    x *= 1e4 / x.sum(axis=1, keepdims=True).clip(min=1)
    np.log1p(x, out=x)
    if mean is None:
        mean = x.mean(0, dtype=np.float64).astype("float32")
        std = x.std(0, dtype=np.float64).astype("float32")
        std[std < 1e-3] = 1
    else:
        mean, std = np.asarray(mean), np.asarray(std)
        if (
            mean.shape != std.shape
            or mean.shape != (x.shape[1],)
            or not np.isfinite(mean).all()
            or not np.isfinite(std).all()
            or np.any(std <= 0)
        ):
            raise ValueError("Expected finite per-gene means and positive standard deviations")
    x -= mean
    x /= std
    return np.clip(x, -10, 10, out=x), mean, std


def select(a, eligible, n_genes=3000):
    """Select batch-aware highly variable genes on eligible cells in input order."""
    import scanpy as sc

    eligible = np.asarray(eligible, bool)
    if eligible.shape != (a.n_obs,) or not eligible.any() or n_genes < 1:
        raise ValueError("Expected a nonempty cell mask and a positive gene count")
    x = a[eligible].copy()
    sc.pp.filter_genes(x, min_cells=20)
    if not x.n_vars:
        raise ValueError("No RNA gene is expressed in at least 20 eligible cells")
    if x.n_vars > n_genes:
        sc.pp.highly_variable_genes(
            x, flavor="seurat_v3", n_top_genes=n_genes, batch_key="batch", span=0.5
        )
        x = x[:, x.var.highly_variable.to_numpy()]
    return x.var_names.to_numpy(dtype=str)
