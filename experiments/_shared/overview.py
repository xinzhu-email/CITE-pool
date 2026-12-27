"""Summarize the four experiments using exported scores alone."""

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

from . import CASES


def summaries(root, section_name=None, destination=None):
    destination = destination or root
    tables = {}
    for section in ("section1", "section2", "section3", "section4"):
        if section_name and section_name != section:
            continue
        rows = []
        for case in CASES:
            if case.split("/")[0] != section:
                continue
            row = pd.read_csv(root / case / "metrics.csv")
            if len(row) != 1 or row.case.iloc[0] != case:
                raise ValueError(f"Unexpected metric rows in {case}")
            if section == "section1":
                scib = pd.read_csv(root / case / "scib.csv")
                fields = ["case", "n_cells", "scib_batch", "scib_bio", "scib_total"]
                row = row.merge(scib[fields], on=["case", "n_cells"], validate="one_to_one")
                if len(row) != 1:
                    raise ValueError(f"scIB input mismatch in {case}")
            if section == "section4":
                spatial = pd.read_csv(root / case / "spatial.csv")
                row["mean_calibrated_mssi"] = spatial.calibrated_mssi.mean()
            rows.append(row)
        tables[section] = pd.concat(rows, ignore_index=True)
        if section in ("section1", "section2"):
            (destination / section).mkdir(parents=True, exist_ok=True)
            tables[section].to_csv(destination / section / "metrics.csv", index=False)
    if not section_name:
        keys = ["case", "n_cells", "n_clusters", "AMI", "ARI",
                "scib_batch", "scib_bio", "scib_total",
                "reconstruction_pearson", "reconstruction_spearman", "reconstruction_stdRMSE",
                "transfer_accuracy", "query_pearson", "reference_pearson",
                "retention_percent", "mean_calibrated_mssi"]
        pd.concat(tables.values(), ignore_index=True)[keys].to_csv(
            destination / "metrics.csv", index=False, float_format="%.8f")
    return tables


def render(root, tables, destination=None):
    destination = destination or root
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9, "pdf.fonttype":42,
                         "text.color":"#192e45", "axes.labelcolor":"#385069",
                         "xtick.color":"#385069", "ytick.color":"#385069"})
    colors = ["#196287", "#d47c31", "#208479"]
    fig, axes = plt.subplots(2, 2, figsize=(10.1, 7.2))
    fig.subplots_adjust(left=.092, right=.98, top=.86, bottom=.11, wspace=.27, hspace=.63)
    fig.text(.092, .952, "CITEpool", size=19, weight="bold")
    fig.text(.092, .914, "Default model  /  Identity, protein recovery and spatial agreement", size=11)
    for ax in axes.flat:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#b8c8d6")
        ax.grid(axis="y", color="#dce6ec", linewidth=.65)
        ax.tick_params(length=0, pad=5, labelsize=8)
        ax.set_axisbelow(True)

    def grouped(ax, labels, series):
        n = len(series)
        for i, (name, values) in enumerate(series):
            bars = ax.bar(np.arange(len(labels)) + (i - (n-1)/2)*.78/n, values,
                          width=.7/n, label=name, color=colors[i])
            ax.bar_label(bars, fmt="%.3f", padding=2.5, fontsize=8)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_ylim(0,1)
        ax.legend(loc="upper center", bbox_to_anchor=(.5,-.17), ncol=n,
                  frameon=False, handlelength=1.1, columnspacing=1.3, fontsize=8)

    a, b, c, d = axes.flat
    a.set_title("A   Cell identity across panels", loc="left", weight="bold", pad=10)
    s1 = tables["section1"]
    grouped(a, ["2 batches","3 batches","7 batches"],
            [(label, s1.loc[s1.case.str.contains("/"+key+"/"), "ARI"])
             for label, key in [("Intersection","intersection"),("Full mosaic","full_panel")]])
    a.set_ylabel("Adjusted Rand index")
    b.set_title("B   Joint reference–query learning", loc="left", weight="bold", pad=10)
    s2 = tables["section2"]
    grouped(b, ["Healthy","Patient","Cross-dataset"],
            [("Transfer accuracy", s2.transfer_accuracy),("Query Pearson", s2.query_pearson)])
    b.set_ylabel("Score")
    c.set_title("C   Clinical cohort reconstruction", loc="left", weight="bold", pad=10)
    clinical = pd.read_csv(root / "section3/protein_metrics.csv").dropna(subset=["pearson"])
    c.scatter(clinical.pearson, clinical.stdRMSE, s=17, alpha=.78, color=colors[0], lw=0)
    c.set(xlabel="Pearson correlation per protein", ylabel="Standardized RMSE (log scale)")
    c.set_yscale("log")
    c.set_yticks([.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
    c.minorticks_off()
    c.text(.97,.95,f"{len(clinical)} proteins",ha="right",va="top",transform=c.transAxes,fontsize=8)
    d.set_title("D   Spatial protein agreement", loc="left", weight="bold", pad=10)
    spatial = pd.read_csv(root / "section4/spatial.csv")
    bars=d.bar(spatial.protein, spatial.calibrated_mssi, color=colors[2], width=.68)
    d.axhline(0, lw=.65, color="#778da1")
    d.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    d.set_ylim(min(0,spatial.calibrated_mssi.min()-.13), max(1,spatial.calibrated_mssi.max()+.14))
    d.set_ylabel("Calibrated MSSI")
    for extension in ["pdf", "png"]:
        fig.savefig(destination / f"overview.{extension}", dpi=250, facecolor="white")
    plt.close(fig)
