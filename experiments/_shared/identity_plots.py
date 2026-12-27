"""Render one annotated embedding and identity table per evaluation population."""

import anndata as ad
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from . import ROOT, CASES


def annotated_cells(obj, case):
    if case.startswith("section1/"):
        panel = "Intersection" if "/intersection/" in case else "Full mosaic"
        return obj.obs.subtype, f"{panel}   /   {obj.obs.batch.nunique()} batches"
    if case.startswith("section2/"):
        evaluation = ad.read_h5ad(ROOT / "data" / case / "evaluation.h5ad", backed="r")
        try:
            query = evaluation.obs.loc[evaluation.obs.role == "Query", "analysis_label"].copy()
        finally:
            evaluation.file.close()
        return query, f"Joint training   /   {case.split('/')[-1]} query"
    if case == "section3":
        return obj.obs.celltype_minor, "Breast cancer cohort"
    labels = pd.read_csv(ROOT / "data/section4/query_annotations.csv.gz", index_col=0)
    return labels.query_annotation, "Colonic tissue   /   Xenium query"


def page(folder, case):
    scores = pd.read_csv(folder / "metrics.csv").iloc[0]
    obj = ad.read_h5ad(folder / "predictions.h5ad", backed="r")
    try:
        labels, title = annotated_cells(obj, case)
        indices = obj.obs_names.get_indexer(labels.index)
        if (indices < 0).any() or len(labels) != scores.n_cells:
            raise ValueError(f"Annotation mismatch for {case}")
        xy = obj.obsm["X_umap_scanvi"][indices]
        leaves = obj.obs.final_leaf.loc[labels.index].astype(str)
    finally:
        obj.file.close()
    labels = labels.astype(str)
    counts = pd.crosstab(labels, leaves).sort_index()
    # Order columns only for display. Each row retains all its predicted leaves.
    first = counts.to_numpy().argmax(axis=0)
    counts = counts.iloc[:, np.argsort(first, kind="stable")]
    shares = counts.div(counts.sum(axis=1), axis=0)
    palette = np.array(plt.get_cmap("tab20").colors)[list(range(0, 20, 2)) + list(range(1, 20, 2))]
    rgb = palette[counts.index.get_indexer(labels) % len(palette)]
    order = np.random.default_rng(0).permutation(len(labels))
    navy, muted = "#192e45", "#546b80"
    fig = plt.figure(figsize=(11.8, 6.6))
    fig.text(.04, .925, title, weight="bold", size=17, color=navy)
    fig.text(.963, .93, f"AMI   {scores.AMI:.3f}      ARI   {scores.ARI:.3f}",
             ha="right", size=12, weight="bold", color="#136c70")
    fig.text(.04, .87, f"{len(labels):,} cells    /    {len(counts)} annotations    /    "
             f"{counts.shape[1]} predicted identities", size=10, color=muted)
    fig.text(.04,.782,"RNA embedding by annotation", size=11, color=navy, weight="bold")
    fig.text(.596,.782,"Predicted identities within each annotation", size=11,
             color=navy, weight="bold")
    ax = fig.add_axes([.035,.157,.38,.58])
    ax.scatter(*xy[order].T, c=rgb[order], s=min(2.5,64000/len(labels)),
               alpha=.76, linewidths=0, rasterized=True)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_axis_off()
    matrix = fig.add_axes([.596,.278,.363,.462])
    im = matrix.imshow(shares.to_numpy(), vmin=0, vmax=1, cmap="Blues", aspect="auto")
    matrix.set_xticks(range(shares.shape[1]), shares.columns, rotation=55, ha="right",
                      fontsize=6.4, rotation_mode="anchor")
    matrix.set_yticks(range(shares.shape[0]), shares.index, fontsize=7.7)
    matrix.tick_params(length=0, colors=navy, axis="both", pad=4)
    matrix.tick_params(axis="y", pad=14)
    for i in range(len(counts)):
        matrix.scatter(-.018, i, transform=matrix.get_yaxis_transform(), s=26,
                       color=palette[i % len(palette)], edgecolors="none", clip_on=False)
    for spine in matrix.spines.values():
        spine.set_color("#ccdae4")
    cax = fig.add_axes([.048,.115,.245,.012])
    colorbar = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0,.25,.5,.75,1])
    colorbar.set_ticklabels(["0%","25%","50%","75%","100%"])
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(length=0, pad=3, labelsize=8, colors=muted)
    fig.text(.048,.145,"Share of cells in each row", size=9, color=muted)
    return fig


def render(root, sections=None, destination=None):
    destination = destination or root
    plt.rcParams.update({"font.family":"DejaVu Sans", "pdf.fonttype":42})
    for section in sections or ("section1", "section2", "section3", "section4"):
        (destination / section).mkdir(parents=True, exist_ok=True)
        with PdfPages(destination / section / "identities.pdf") as pdf:
            for case in CASES:
                if case.split("/")[0] == section:
                    fig = page(root / case, case)
                    pdf.savefig(fig, dpi=230)
                    plt.close(fig)
