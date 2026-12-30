"""Compare two antibody panels in the 2-, 3- and 7-batch experiments.

COMBAT (E1__HV and s1p1–s1p3)  https://doi.org/10.5281/zenodo.6120249
COMBAT study record  https://ega-archive.org/studies/EGAS00001005493
Keenan (E2__HD-4 and s2p2)  https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE210065
Hao (E3__P8 and s3p1–s3p3)  https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE164378

Large files. Prepared inputs for this section total about 918 MiB.
Raw downloads may be much larger. See data/README.md before downloading.
"""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

import citepool as cp
from citepool.identity._targets import _protein_clr

TARGETS = {"CD19": "B", "CD4": "CD4", "CD8": "CD8", "CD56": "NK", "CD14": "cMono"}


def figure_2e(tree, subtype):
    """Compare each terminal RNA pseudo-marker with the model's final calls."""
    pred = tree.labels.pred
    counts = pd.crosstab(pred, subtype.loc[pred.index])
    rows, histograms = [], []
    # log10(p / (1 - p)) = logit / ln(10), even for nearly saturated sigmoid scores.
    bins = np.arange(-30, 30.001, 0.4)
    for leaf, parent, z in tree.terminal_logits():
        target = pred.loc[z.index].eq(leaf)
        if target.nunique() < 2:
            continue
        rows.append({
            "node": leaf,
            "cell_type": counts.loc[leaf].idxmax(),
            "comparison_pool": parent or "all cells",
            "n_positive": target.sum(),
            "n_negative": (~target).sum(),
            "AUROC": roc_auc_score(target, z),
        })
        log_odds = z / np.log(10)
        edges = bins.copy()
        edges[0] = min(edges[0], log_odds.min())
        edges[-1] = max(edges[-1], log_odds.max())
        for positive in (False, True):
            n = np.histogram(log_odds[target == positive], bins=edges)[0]
            histograms.append(pd.DataFrame({
                "node": leaf,
                "target": positive,
                "log10_odds_from": edges[:-1],
                "log10_odds_to": edges[1:],
                "count": n,
                "density": n / n.sum() / np.diff(edges),
            }))
    if not rows:
        raise ValueError("Figure 2e requires at least two predicted identities")
    pd.DataFrame(rows).to_csv(tree.path / "figure_2e.csv", index=False)
    pd.concat(histograms).to_csv(tree.path / "figure_2e_histograms.csv", index=False)


def figure_2f(source, out):
    """Hold out five antibodies from the full panel and score RNA pseudo-markers."""
    cells = ad.read_h5ad(source)
    antibody = cells.var["feature_types"].eq("Antibody Capture").to_numpy()
    if "protein_measurement_mask" not in cells.obsm:
        raise ValueError("Figure 2f requires the full panel with protein_measurement_mask")
    names, clr, measured, _ = _protein_clr(cells, fixed_clusters=True, from_clr=False)
    held_out = names.isin(TARGETS)
    if held_out.sum() != len(TARGETS):
        raise ValueError("Expected exactly one antibody column for each held-out marker")

    # Keep same-named RNA genes. AnnData variable slicing does not slice obsm.
    keep = np.ones(cells.n_vars, dtype=bool)
    keep[antibody] = ~held_out
    training = ad.AnnData(
        X=cells.X[:, keep],
        obs=cells.obs[["batch"]].copy(),
        var=cells.var.loc[keep].copy(),
        obsm={"protein_measurement_mask": measured[:, ~held_out]},
    )
    tree = cp.fit_identity(training, out, resolution=1.0)
    scores = tree.root_pseudomarkers.loc[cells.obs_names]

    # Name each root after fitting. Local heads compare siblings only.
    broad = cells.obs["subtype"].astype(str).str.split(".").str[0]
    counts = pd.crosstab(tree.labels.root, broad)
    groups = counts.idxmax(axis=1)
    counts.assign(mapped=groups).to_csv(tree.path / "root_mapping.csv")
    if not set(TARGETS.values()).issubset(groups.values):
        raise ValueError("A target cell type has no matching root")
    # A maximum preserves the range of independent sigmoid scores.
    pseudo = pd.DataFrame(
        {
            marker: scores.loc[:, groups.index[groups == group]].max(axis=1)
            for marker, group in TARGETS.items()
        }
    )
    pseudo.to_csv(tree.path / "pseudo_markers.csv.gz", index_label="id")

    # The original full-panel CLR values are used only for evaluation.
    rows = []
    for marker, group in TARGETS.items():
        col = names.get_loc(marker)
        use = measured[:, col]
        y = broad[use].eq(group)
        if y.nunique() < 2:
            raise ValueError(f"{marker} needs measured cells in both evaluation groups")
        p, a = pseudo.loc[use, marker], clr[use, col]
        rows.append(
            [
                marker,
                group,
                roc_auc_score(y, a),
                roc_auc_score(y, p),
                pearsonr(p, a).statistic,
                spearmanr(p, a).statistic,
            ]
        )
    columns = [
        "marker",
        "cell_type",
        "protein_auroc",
        "pseudo_marker_auroc",
        "pearson",
        "spearman",
    ]
    pd.DataFrame(rows, columns=columns).to_csv(tree.path / "figure_2f.csv", index=False)


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1]
    data = base / "data/section1"
    out = base / "outputs/section1"

    parser = ArgumentParser()
    single = parser.add_mutually_exclusive_group()
    single.add_argument(
        "--figure-2d-only", action="store_true", help="Fit the 7-batch full-panel marker model"
    )
    single.add_argument(
        "--figure-2e-only", action="store_true", help="Fit only the 7-batch RNA pseudo-markers"
    )
    single.add_argument(
        "--figure-2f-only", action="store_true", help="Run just the masked experiment"
    )
    args = parser.parse_args()
    if args.figure_2d_only:
        cp.fit_identity(data / "full_panel/expr3.h5ad", out / "figure_2d", resolution=1.5)
        raise SystemExit(0)
    if args.figure_2e_only:
        cells = ad.read_h5ad(data / "intersection/expr3.h5ad")
        subtype = cells.obs.pop("subtype")
        tree = cp.fit_identity(cells, out / "figure_2e", resolution=1.5)
        figure_2e(tree, subtype)
        raise SystemExit(0)
    if args.figure_2f_only:
        figure_2f(data / "full_panel/expr2.h5ad", out / "masked")
        raise SystemExit(0)

    cases = list(product(("intersection", "full_panel"), ("expr1", "expr2", "expr3")))
    if not all((data / panel / f"{exp}.h5ad").is_file() for panel, exp in cases):
        raise FileNotFoundError(
            "See data/README.md for all six inputs or run examples/two_batch.py"
        )

    for panel, experiment in cases:
        source = data / panel / f"{experiment}.h5ad"
        for resolution in (0.1, 0.5, 1.0, 1.5):
            dest = out / panel / experiment / f"r{resolution:.1f}"
            if (panel, experiment, resolution) == ("intersection", "expr3", 1.5):
                cells = ad.read_h5ad(source)
                subtype = cells.obs.pop("subtype")
                run = cp.fit(cells, dest, resolution=resolution)
                figure_2e(cp.IdentityRun(run.path / "identity"), subtype)
                del cells
            else:
                cp.fit(source, dest, resolution=resolution)

    figure_2f(data / "full_panel/expr2.h5ad", out / "masked")
