"""Fixed-identity RNA embedding and protein prediction."""

from dataclasses import asdict
from pathlib import Path
import json

import pandas as pd

from .._io import CITEpoolRun, Data, IdentityRun, destination, device_name, read, rna_counts
from ..config import RepresentationConfig
from ..identity._targets import prepare_fixed_protein_targets


def embed(
    data: Data,
    output_dir,
    *,
    identity: IdentityRun,
    protein=None,
    labels: pd.Series | None = None,
    classification_leaf_weights=None,
    scvi_epochs=100,
    scanvi_epochs=50,
    device="auto",
    seed=2026,
    compute_umap=False,
) -> CITEpoolRun:
    """Train scVI, fixed-label scANVI and a masked protein decoder.

    Use the reference marker set for all cells. Supply labels indexed by cell
    ID when adding query cells. Only measured cells need rows in protein.
    """
    from ._training import train_parent_set_scanvi

    if min(scvi_epochs, scanvi_epochs) < 1:
        raise ValueError("Both training stages need at least one epoch")
    out = Path(output_dir)
    device = device_name(device)
    counts = rna_counts(data)
    genes = identity.markers
    rna = counts[:, genes].copy()
    del counts
    cells = rna.obs.copy()
    if labels is None:
        calls = identity.labels
        labels = calls.pred
        if not cells.batch.astype(str).eq(calls.batch.reindex(cells.index)).all():
            raise ValueError("Identity and RNA batches disagree")
    if (
        not isinstance(labels, pd.Series)
        or not labels.index.is_unique
        or len(labels) != len(cells)
        or labels.reindex(cells.index).isna().any()
        or labels.astype(str).str.strip().eq("").any()
    ):
        raise ValueError("Provide one fixed identity for each RNA cell, indexed by cell ID")
    cells["fixed_cluster"] = labels.reindex(cells.index).astype(str).to_numpy()
    rna.obs = cells.copy()
    target = read(data if protein is None else protein)
    if (
        "batch" in target.obs
        and not target.obs.batch.astype(str)
        .eq(cells.batch.reindex(target.obs_names).astype(str))
        .all()
    ):
        raise ValueError("Protein and RNA batches disagree")
    from_clr = (
        "feature_types" not in target.var
        or not target.var.feature_types.eq("Antibody Capture").any()
    )
    if from_clr and not {"original_clr", "normalized_mask"}.issubset(target.layers):
        raise ValueError(
            "Protein file needs raw antibody counts or original_clr and normalized_mask"
        )
    config = RepresentationConfig(
        rna_h5ad=None,
        taxonomy_dir=None,
        output_dir=destination(out / "representation"),
        protein_target_h5ad=out / "prepared/cluster_translated_marker_targets.h5ad",
        n_hvg=len(genes),
        classification_leaf_weights=classification_leaf_weights or {},
        seed=seed,
        scvi_epochs=scvi_epochs,
        scanvi_epochs=scanvi_epochs,
        compute_umap=compute_umap,
        accelerator="gpu" if device == "cuda" else "cpu",
    )
    targets = prepare_fixed_protein_targets(
        target, cells, destination(out / "prepared"), from_clr=from_clr
    )
    del target
    summary = train_parent_set_scanvi(config, fixed_data=rna)
    for name, info in (
        ("config", asdict(config)),
        ("summary", dict(targets=targets, representation=summary)),
    ):
        (out / f"workflow_{name}.json").write_text(
            json.dumps(info, indent=2, default=str) + "\n"
        )
    return CITEpoolRun(out)
