"""Evaluate section 4 predictions with calibrated multiscale spatial SSIM.

The input archive contains Xenium barcodes, registered pixel coordinates and a
fixed comparison mask, plus CODEX coordinates and raw intensities for the six
shared markers. CODEX cells must have codex_common = 1. Epithelial and mregDC
annotations are excluded on both sides for scoring only. The two tissue sections
are compared on a common grid, without pairing individual cells.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter


from . import DATA

INPUTS = DATA / "section4/evaluation/spatial_maps.npz"
GRID_UM = 5.0
UM_PER_PIXEL = 0.5080970005383941
SCALES_UM = (5, 10, 25, 50, 100)
N_PERMUTATIONS = 12
SEED = 20260902


def load_maps(run_root):
    model = ad.read_h5ad(run_root / "section4/reconstructed_protein.h5ad")
    with np.load(INPUTS, allow_pickle=False) as source:
        ids = pd.Index(source["query_barcodes"])
        markers = pd.Index(source["protein_names"])
        included = source["query_included"]
        xy = source["query_xy"][included]
        codex_xy = source["codex_xy"]
        codex = np.arcsinh(source["codex_intensities"] / 5)

    query = model.obs_names[model.obs_names.str.startswith("spatial::")]
    if (not query.is_unique or not ids.is_unique or len(query) != len(ids)
            or not query.isin(ids).all()):
        raise ValueError("The spatial query barcodes do not match the evaluation input")
    if not model.var_names.is_unique or not markers.isin(model.var_names).all():
        raise ValueError("Missing or duplicated protein names in the reconstruction")
    selected = model[ids[included], markers].X
    if hasattr(selected, "toarray"):
        selected = selected.toarray()
    predicted = np.asarray(selected, dtype=np.float32)
    if not np.isfinite(predicted).all() or not np.isfinite(codex).all():
        raise ValueError("Protein maps must have finite values")
    return xy, predicted, codex_xy, codex, markers


def grid_indices(xy, origin, step, shape):
    x = np.floor((xy[:, 0] - origin[0]) / step).astype(int)
    y = np.floor((xy[:, 1] - origin[1]) / step).astype(int)
    return np.clip(y, 0, shape[0] - 1), np.clip(x, 0, shape[1] - 1)


def bin_sum(indices, shape, values=1.0):
    grid = np.zeros(shape, dtype=np.float64)
    np.add.at(grid, indices, values)
    return grid


def normalize(field, valid):
    values = field[valid]
    median = np.median(values)
    mad = np.median(np.abs(values - median))
    z = (field - median) / max(1.4826 * mad, 1e-6)
    return np.clip((z + 3) / 6, 0, 1)


def local_ssim(x, y, valid):
    def moment(a):
        return gaussian_filter(a, 1, mode="nearest")

    mx, my = moment(x), moment(y)
    vx = np.maximum(moment(x * x) - mx * mx, 0)
    vy = np.maximum(moment(y * y) - my * my, 0)
    cov = moment(x * y) - mx * my
    c1, c2 = 0.01**2, 0.03**2
    num = (2 * mx * my + c1) * (2 * cov + c2)
    den = (mx * mx + my * my + c1) * (vx + vy + c2)
    return float(np.mean((num / den)[valid]))


def multiscale(scores):
    return np.exp(np.mean(np.log(np.clip(scores, 1e-6, None)), axis=-1))


def evaluate(run_root):
    xy, predicted, codex_xy, codex, markers = load_maps(run_root)
    rng = np.random.default_rng(SEED)
    origin = np.minimum(xy.min(axis=0), codex_xy.min(axis=0))
    limit = np.maximum(xy.max(axis=0), codex_xy.max(axis=0))
    step = GRID_UM / UM_PER_PIXEL
    shape = tuple(int(np.ceil(span / step)) + 1 for span in (limit - origin)[::-1])
    cells = grid_indices(xy, origin, step, shape)
    split = rng.integers(0, 2, len(codex))
    halves = [grid_indices(codex_xy[split == i], origin, step, shape) for i in (0, 1)]
    counts = [bin_sum(index, shape) for index in [cells, *halves]]
    rows = []
    for j, marker in enumerate(markers):
        pred_sum = bin_sum(cells, shape, predicted[:, j])
        measured = [bin_sum(halves[i], shape, codex[split == i, j]) for i in (0, 1)]
        shuffled = [bin_sum(cells, shape, rng.permutation(predicted[:, j]))
                    for _ in range(N_PERMUTATIONS)]
        observed, self_split = [], []
        null = np.empty((N_PERMUTATIONS, len(SCALES_UM)))
        for s, scale in enumerate(SCALES_UM):
            sigma = scale / GRID_UM
            density = [gaussian_filter(n, sigma, mode="constant") for n in counts]
            valid = (density[0] > 0.10) & (density[1] > 0.10) & (density[2] > 0.10)
            if not valid.any():
                raise ValueError(f"No common tissue at scale {scale} um")

            def smooth(total, n):
                return gaussian_filter(total, sigma, mode="constant") / np.maximum(n, 1e-8)

            c0, c1 = (smooth(measured[i], density[i + 1]) for i in (0, 1))
            truth = normalize((c0 + c1) / 2, valid)
            self_split.append(local_ssim(normalize(c0, valid), normalize(c1, valid), valid))
            for k, field in enumerate([pred_sum, *shuffled]):
                score = local_ssim(normalize(smooth(field, density[0]), valid), truth, valid)
                if k == 0:
                    observed.append(score)
                else:
                    null[k - 1, s] = score

        observed_score = multiscale(observed)
        split_score = multiscale(self_split)
        random_scores = multiscale(null)
        baseline = random_scores.mean()
        sd = random_scores.std(ddof=1)
        rows.append({
            "protein": marker,
            "mssi_observed": observed_score,
            "mssi_codex_self_split": split_score,
            "mssi_random_mean": baseline,
            "mssi_random_sd": sd,
            "calibrated_mssi": (observed_score - baseline) / max(split_score - baseline, 1e-6),
            "random_null_z": (observed_score - baseline) / max(sd, 1e-6),
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = evaluate(args.run_root.expanduser())
    output = args.output.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output, index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
