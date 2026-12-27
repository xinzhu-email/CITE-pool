"""Export final predictions, embeddings and scores from one completed run."""
from __future__ import annotations

from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from . import ROOT


def identity_scores(labels, predictions):
    if pd.isna(labels).any() or pd.isna(predictions).any():
        raise ValueError("Missing annotations or predictions")
    return dict(n_cells=len(labels), n_clusters=pd.Series(predictions).nunique(),
                AMI=adjusted_mutual_info_score(labels, predictions),
                ARI=adjusted_rand_score(labels, predictions))


def protein_scores(names, truth, prediction, mask):
    """Each marker contributes equally to a mean over defined metrics."""
    rows = []
    for j, name in enumerate(names):
        observed = np.asarray(truth[mask[:, j], j], dtype=float)
        estimated = np.asarray(prediction[mask[:, j], j], dtype=float)
        if not np.isfinite(observed).all() or not np.isfinite(estimated).all():
            raise ValueError(f"Nonfinite values for {name}")
        row = dict(marker=name, n_values=len(observed), pearson=np.nan,
                   spearman=np.nan, stdRMSE=np.nan, mae=np.nan)
        if len(observed):
            row["mae"] = np.abs(observed - estimated).mean()
            if np.ptp(observed) > 0:
                row["stdRMSE"] = np.sqrt(np.mean((observed - estimated)**2)) / observed.std()
                if np.ptp(estimated) > 0:
                    row["pearson"] = np.corrcoef(observed, estimated)[0, 1]
                    row["spearman"] = spearmanr(observed, estimated).statistic
        rows.append(row)
    return pd.DataFrame(rows)


def transfer_accuracy(labels, predictions, reference):
    """Assign each leaf its most frequent reference label, breaking ties by name."""
    counts = pd.crosstab(predictions[reference], labels[reference])
    mapping = counts.reindex(sorted(counts.columns), axis=1).idxmax(axis=1)
    mapped = predictions[~reference].map(mapping).fillna("Unmapped")
    return (mapped == labels[~reference]).mean()


def evaluate(case, obj):
    x = obj.X
    labels = obj.obs["final_leaf"].astype(str)
    mask = np.asarray(obj.layers["normalized_mask"], bool)
    target = obj.layers["target"]
    scores = dict(case=case, total_cells=len(labels), proteins=obj.n_vars)
    subsets = {"reconstruction": mask}
    if case.startswith("section1/"):
        scores.update(identity_scores(obj.obs["subtype"], labels))
    elif case.startswith("section2/"):
        held = ad.read_h5ad(ROOT / "data" / case / "evaluation.h5ad")
        if not held.obs_names.equals(obj.obs_names) or not held.var_names.equals(obj.var_names):
            raise ValueError("Prediction and evaluation axes do not match")
        reference = held.obs.role.eq("Reference").to_numpy()
        if not reference.any() or reference.all() or not np.array_equal(mask.any(1), reference):
            raise ValueError("Invalid query mask")
        if held.obs.analysis_label.isna().any():
            raise ValueError("Missing evaluation label")
        truth = held.obs.analysis_label.astype(str)
        scores["transfer_accuracy"] = transfer_accuracy(truth, labels, reference)
        scores.update(identity_scores(truth[~reference], labels[~reference]))
        target = held.X
        subsets = {"reference": mask, "query": np.broadcast_to(~reference[:, None], mask.shape)}
    elif case == "section3":
        scores.update(identity_scores(obj.obs["celltype_minor"], labels))
    elif case == "section4":
        query = pd.read_csv(ROOT / "data/section4/query_annotations.csv.gz", index_col=0)
        if not query.index.equals(obj.obs_names[obj.obs_names.str.startswith("spatial::")]):
            raise ValueError("Spatial query coverage or order differs")
        if mask[obj.obs_names.isin(query.index)].any():
            raise ValueError("Query has measured protein targets")
        scores.update(identity_scores(query["query_annotation"], labels.loc[query.index]))
        subsets = {"reference": mask}

    per_marker = []
    for name, valid in subsets.items():
        table = protein_scores(obj.var_names, target, x, valid)
        table.insert(0, "subset", name)
        per_marker.append(table)
        for metric in ("pearson", "spearman", "stdRMSE", "mae"):
            scores[f"{name}_{metric}"] = table[metric].mean()
        scores[name + "_valid_pearson"] = table.pearson.count()
    if case.startswith("section2/"):
        scores["retention_percent"] = 100 * scores["query_pearson"] / scores["reference_pearson"]
    return pd.DataFrame([scores]), pd.concat(per_marker, ignore_index=True)


def export(case: str, runs: Path, output: Path):
    folder = runs / case
    model = folder / "citepool_refined" if case.startswith("section1/") else folder
    obj = ad.read_h5ad(model / "reconstructed_protein.h5ad")
    if not obj.obs_names.is_unique or not obj.var_names.is_unique or not np.isfinite(obj.X).all():
        raise ValueError("Invalid reconstruction")
    embedding = ad.read_h5ad(model / "official_scanvi_parent_set.h5ad", backed="r")
    try:
        if not obj.obs_names.equals(embedding.obs_names):
            raise ValueError("Embedding and prediction indices differ")
        for key in ("X_scanvi", "X_umap_scanvi"):
            arr = np.asarray(embedding.obsm[key])
            if not np.isfinite(arr).all():
                raise ValueError(f"Invalid coordinates in {key}")
            obj.obsm[key] = arr
    finally:
        embedding.file.close()
    scores, detail = evaluate(case, obj)
    dest = output / case
    dest.mkdir(parents=True, exist_ok=True)
    scores.to_csv(dest / "metrics.csv", index=False)
    detail.to_csv(dest / "protein_metrics.csv", index=False)
    obj.write_h5ad(dest / "predictions.h5ad", compression="gzip", compression_opts=1)
    print(scores.to_string(index=False))
