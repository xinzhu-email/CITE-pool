"""Prepare cluster-aware, batch-translated protein reconstruction targets."""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from .. import __version__
from .._counts import dense


def _finite_median(values: np.ndarray) -> np.ndarray:
    """Median over observed values; an entirely unobserved column stays NaN."""
    if np.isfinite(values).all():
        return np.median(values, axis=0)
    return np.ma.median(np.ma.masked_invalid(values), axis=0).filled(np.nan)


def prepare_fixed_protein_targets(
    data: ad.AnnData, cells: pd.DataFrame, output_dir: Path,
    *, from_clr: bool = False,
) -> dict[str, object]:
    """Translate measured ADTs by fixed cluster and batch, keeping RNA-only rows.

    For precomputed protein inputs, use only the original CLR and measurement
    mask. The previous translation in X may depend on unrelated annotations.
    """
    if (not cells.index.is_unique or not data.obs_names.is_unique
            or not data.obs_names.isin(cells.index).all()):
        raise ValueError("Protein cell IDs must be unique and belong to the RNA input")
    if cells[["batch", "fixed_cluster"]].isna().any().any():
        raise ValueError("every cell needs a batch and a fixed cluster")
    output_dir.mkdir(parents=True, exist_ok=True)
    return _write_translated_targets(
        data, cells, output_dir, group_key="fixed_cluster",
        all_proteins=True, marker_source="original_clr" if from_clr else "input_antibody_features",
        reference_markers=pd.Index([], dtype=str), marker_reference=None,
        fixed_clusters=True, from_clr=from_clr,
    )


def _protein_clr(
    data: ad.AnnData, *, fixed_clusters: bool, from_clr: bool,
) -> tuple[pd.Index, np.ndarray, np.ndarray, str | None]:
    if from_clr:
        protein_names = data.var_names.astype(str)
        values = dense(data.layers["original_clr"])
        measurement_key = "normalized_mask"
        mask = data.layers[measurement_key]
    else:
        feature = data.var["feature_types"].astype(str).eq("Antibody Capture").to_numpy()
        protein_names = pd.Index(
            data.var.loc[feature, "feature_name"].astype(str)
            if "feature_name" in data.var
            else data.var_names[feature].astype(str)
        )
        values = dense(data.X[:, feature])
        measurement_key = "protein_measurement_mask"
        mask = data.obsm.get(measurement_key)
        if mask is not None and mask.shape == data.shape:
            mask = mask.iloc[:, feature] if isinstance(mask, pd.DataFrame) else mask[:, feature]
    if protein_names.duplicated().any():
        raise ValueError("protein feature names are duplicated")
    if mask is None:
        measurement_key = None
        observed = np.ones(values.shape, dtype=bool)
    else:
        if mask.shape != values.shape:
            raise ValueError(f"{measurement_key} must align with proteins or all variables")
        mask = dense(mask)
        if fixed_clusters and not np.isin(mask, [0, 1]).all():
            raise ValueError(f"{measurement_key} must contain only boolean/0/1 values")
        observed = mask.astype(bool)
        if not fixed_clusters and not observed.any(axis=1).all():
            raise ValueError("every cell must have at least one measured protein")
    if fixed_clusters:
        if not observed.any():
            raise ValueError("at least one measured antibody target is required")
        values = np.where(observed, values, 0)
        if from_clr:
            clr = values.astype(np.float32)
            if not np.isfinite(clr).all():
                raise ValueError("observed original_clr values must be finite")
            return protein_names, clr, observed, measurement_key
        from .._counts import _validate_counts

        _validate_counts(values, "Observed protein matrix")
    log_value = np.log1p(values.astype(np.float32))
    if observed.all():
        all_protein_clr = log_value - log_value.mean(axis=1, keepdims=True)
    else:
        n_observed = observed.sum(axis=1, keepdims=True)
        center = np.where(observed, log_value, 0).sum(axis=1, keepdims=True) / np.maximum(n_observed, 1)
        all_protein_clr = np.where(observed, log_value - center, 0).astype(np.float32)
    return protein_names, all_protein_clr, observed, measurement_key


def _write_translated_targets(
    data: ad.AnnData, cells: pd.DataFrame, output_dir: Path, *,
    group_key: str, all_proteins: bool, marker_source: str,
    reference_markers: pd.Index, marker_reference: ad.AnnData | None,
    fixed_clusters: bool, from_clr: bool = False,
) -> dict[str, object]:
    protein_names, all_protein_clr, observed, measurement_key = _protein_clr(
        data, fixed_clusters=fixed_clusters, from_clr=from_clr,
    )
    selected_names = protein_names if all_proteins else reference_markers
    selected_columns = protein_names.get_indexer(selected_names)
    if np.any(selected_columns < 0):
        missing = selected_names[selected_columns < 0].tolist()
        raise KeyError(f"proteins absent from raw data: {missing}")
    selected_observed = observed[:, selected_columns]
    original = all_protein_clr[:, selected_columns].copy()
    if fixed_clusters and not cells.index.equals(data.obs_names):
        # Reference-only ADT files may be shuffled and omit all query rows.
        rows = cells.index.get_indexer(data.obs_names)
        shape = (len(cells), len(selected_names))
        aligned = np.zeros(shape, dtype=np.float32)
        aligned_mask = np.zeros(shape, dtype=bool)
        aligned[rows] = original
        aligned_mask[rows] = selected_observed
        original, selected_observed = aligned, aligned_mask
    shifted = original.copy()
    groups = cells[group_key].astype(str).to_numpy()
    batches = cells.batch.astype(str).to_numpy()
    # RNA-only rows must not turn a single-batch cluster into a replicated one.
    measured = selected_observed.any(axis=1) if fixed_clusters else np.ones(data.n_obs, dtype=bool)
    direct_shift: dict[tuple[str, str], np.ndarray] = {}
    group_batch_counts: list[dict[str, object]] = []
    for group in sorted(pd.unique(groups)):
        use_group = (groups == group) & measured
        present = sorted(pd.unique(batches[use_group]))
        centers = {
            batch: _finite_median(np.where(selected_observed[use_group & (batches == batch)], original[use_group & (batches == batch)], np.nan))
            for batch in present
        }
        for batch in present:
            group_batch_counts.append({
                "node": group,
                "batch": batch,
                "n_cells": int(np.sum(use_group & (batches == batch))),
                "node_n_batches": len(present),
            })
        if len(present) < 2:
            continue
        target = _finite_median(np.stack([centers[x] for x in present]))
        for batch in present:
            direct_shift[(group, batch)] = target - centers[batch]

    fallback: dict[str, np.ndarray] = {}
    for batch in sorted(pd.unique(batches)):
        candidates = [
            delta for (_, current_batch), delta in direct_shift.items()
            if current_batch == batch
        ]
        fallback[batch] = (
            np.nan_to_num(_finite_median(np.stack(candidates)), nan=0.0)
            if candidates
            else np.zeros(len(selected_names), dtype=np.float32)
        )

    center_rows: list[dict[str, object]] = []
    for group in sorted(pd.unique(groups)):
        use_group = (groups == group) & measured
        present = sorted(pd.unique(batches[use_group]))
        replicated = len(present) >= 2
        for batch in present:
            use = use_group & (batches == batch)
            before = _finite_median(np.where(selected_observed[use], original[use], np.nan))
            delta = direct_shift[(group, batch)] if replicated else fallback[batch]
            shifted[use] += np.where(selected_observed[use], np.nan_to_num(delta, nan=0.0), 0)
            after = _finite_median(np.where(selected_observed[use], shifted[use], np.nan))
            for protein_index, protein in enumerate(selected_names):
                center_rows.append({
                    "node": group,
                    "batch": batch,
                    "marker": protein,
                    "n_cells": int(use.sum()),
                    "node_replicated": replicated,
                    "shift_source": "node_batch" if replicated else "batch_fallback",
                    "center_before": float(before[protein_index]),
                    "translation": float(delta[protein_index]),
                    "center_after": float(after[protein_index]),
                })

    obs = cells[["batch", "fixed_cluster"]].copy() if fixed_clusters else data.obs.copy()
    obs["supervision_node"] = groups
    target_data = ad.AnnData(
        X=shifted.astype(np.float32),
        obs=obs,
        var=pd.DataFrame(index=pd.Index(selected_names, name="protein")),
    )
    target_data.layers["original_clr"] = original.astype(np.float32)
    target_data.layers["normalized_mask"] = selected_observed
    for layer in ("assigned_peak_state", "state_supervision_mask"):
        if (
            not all_proteins
            and marker_reference is not None
            and layer in marker_reference.layers
        ):
            target_data.layers[layer] = np.asarray(marker_reference.layers[layer])
    target_data.uns["normalization"] = {
        "method": "all_protein_clr_then_supervision_node_batch_translation",
        "group_key": group_key,
        "within_group_scale_changed": False,
        "single_batch_node_policy": "replicated-node-derived batch fallback",
        "marker_source": marker_source,
        "feature_scope": "all_proteins" if all_proteins else "marker_subset",
        "direction_marker_names": reference_markers.tolist(),
        "citepool_version": __version__,
        "measurement_mask_key": measurement_key,
        "clr_center_scope": "precomputed" if from_clr else "observed_proteins",
    }
    target_path = output_dir / "cluster_translated_marker_targets.h5ad"
    target_data.write_h5ad(target_path, compression="gzip")
    pd.DataFrame(center_rows).to_csv(
        output_dir / "translation_centers.csv", index=False
    )
    group_batch = pd.DataFrame(group_batch_counts)
    group_batch.to_csv(output_dir / "node_batch_counts.csv", index=False)
    summary = {
        "citepool_version": __version__,
        "n_cells": int(target_data.n_obs),
        "n_batches": int(pd.unique(batches).size),
        "n_proteins": int(len(selected_names)),
        "n_direction_markers": int(len(reference_markers)),
        "feature_scope": "all_proteins" if all_proteins else "marker_subset",
        "n_supervision_nodes": int(pd.unique(groups).size),
        "n_internal_node_cells": 0 if fixed_clusters else int(
            cells.assigned_node_kind.astype(str).eq("internal").sum()
        ),
        "n_single_batch_node_cells": int(group_batch.loc[
            group_batch.node_n_batches.eq(1), "n_cells"
        ].sum()),
        "decoder_pairs": int(np.prod(target_data.shape)),
        "target": str(target_path),
    }
    if fixed_clusters:
        summary["n_supervised_cells"] = int(measured.sum())
        summary["n_measured_pairs"] = int(selected_observed.sum())
    else:
        summary["taxonomy"] = str(output_dir / "taxonomy")
    (output_dir / "preparation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    return summary
