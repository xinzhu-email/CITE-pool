"""Fit an identity tree and use its marker panel to learn an RNA representation."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
import pandas as pd
import torch
from ._io import CITEpoolRun, IdentityRun, Data, read, rna_counts, device_name, destination
from ._markers import effective_weights, marker_table
from .identity import ProteinIdentityConfig, infer_identity
from .classifier import fit_root, select, transform
from .refinement import refine
from .refinement import _otsu


def _protein_tree(source, output, resolution, device, normalization):
    """Use only the measured antibody columns and preserve their batch mask."""
    raw = read(source)
    if (
        "feature_types" not in raw.var
        or not raw.var.feature_types.eq("Antibody Capture").any()
    ):
        raise ValueError(
            "Provide antibody counts in X with var['feature_types'] == 'Antibody Capture', or supply a taxonomy."
        )
    if normalization == "clr":
        from .identity._targets import _protein_clr

        _protein_clr(raw, fixed_clusters=True, from_clr=False)
    extra = (
        ("--protein-mask-obsm-key", "protein_measurement_mask")
        if "protein_measurement_mask" in raw.obsm
        else ()
    )
    with TemporaryDirectory(prefix="citepool-") as temp:
        if isinstance(source, (str, Path)):
            path = Path(source)
        else:
            path = Path(temp) / "protein.h5ad"
            raw.write_h5ad(path)
        infer_identity(
            ProteinIdentityConfig(
                input_h5ad=path,
                output_dir=output,
                initial_resolution=float(resolution),
                device=device,
                seed=0,
                normalization=normalization,
                extra_args=extra,
            )
        )
    return output


def fit_identity(
    data: Data,
    output_dir,
    *,
    protein=None,
    taxonomy=None,
    resolution=1.0,
    genes=None,
    n_genes=3000,
    marker_reference=None,
    normalization="clr",
    rna_only=False,
    seed=2026,
    device="auto",
    refinement_device=None
) -> IdentityRun:
    """Learn protein identities, linear RNA heads and cross-validated RNA splits.

    Provide a combined count matrix, separate ADT counts on a subset of matching
    cells, or an existing protein taxonomy directory. For a preselected RNA
    feature set supply genes in order and marker_reference with full RNA counts.
    Local heads use device unless refinement_device is set explicitly.
    rna_only=True starts at a single root for an RNA refinement diagnostic.
    """
    if sum([protein is not None, taxonomy is not None, rna_only]) > 1:
        raise ValueError("Choose one identity source")
    device = device_name(device)
    local_device = device if refinement_device is None else device_name(refinement_device)
    if normalization not in ("none", "clr") or resolution <= 0:
        raise ValueError("Use a positive resolution and either clr or none normalization")
    out = destination(output_dir)
    a = rna_counts(data)
    if rna_only:
        names = select(a, np.ones(a.n_obs, bool), n_genes)
        x = transform(a[:, names].X)[0]
        roots = np.full(a.n_obs, "RNA_ROOT", object)
    else:
        if taxonomy is None:
            taxonomy = _protein_tree(
                data if protein is None else protein,
                out / "protein",
                resolution,
                device,
                normalization,
            )
        roots, z, x, ck = fit_root(
            a, taxonomy, genes=genes, n_genes=n_genes, seed=seed, device=device
        )
        names = np.asarray(ck["genes"], str)
        torch.save(ck, out / "root.pt")
        np.savez_compressed(
            out / "root_scores.npz",
            logits=z,
            leaves=np.asarray(ck["leaves"], str),
            ids=a.obs_names.to_numpy(str),
        )
        full = (
            a if marker_reference is None else rna_counts(marker_reference)[a.obs_names].copy()
        )
        counts = full[:, names].X.copy()
        counts.eliminate_zeros()
        selected, ranks = marker_table(
            names, ck["leaves"], counts, full.X.sum(axis=1), roots, effective_weights(ck)
        )
        pd.DataFrame({"gene": selected}).to_csv(out / "markers.csv", index=False)
        ranks[ranks.selected].to_csv(out / "markers_by_identity.csv", index=False)
        del full, counts, ck, z, ranks
    calls = refine(a, roots, names, x, out, device=local_device, seed=seed)
    info = dict(
        cells=len(calls),
        batches=calls.batch.nunique(),
        roots=calls.root.nunique(),
        terminal_identities=calls.pred.nunique(),
        seed=seed,
        device=device,
        refinement_device=local_device,
        rna_projection=dict(method="soft_otsu", slope=_otsu.SLOPE, steps=_otsu.STEPS,
                            learning_rate=_otsu.LEARNING_RATE),
        genes=len(names),
        source=(
            "rna" if rna_only else ("inferred" if (out / "protein").exists() else "supplied")
        ),
        resolution=float(resolution) if (out / "protein").exists() else None,
    )
    (out / "identity.json").write_text(json.dumps(info, indent=2) + "\n")
    return IdentityRun(out)


def fit(
    data: Data,
    output_dir,
    *,
    protein=None,
    resolution=1.0,
    device="auto",
    seed=2026,
    scvi_epochs=100,
    scanvi_epochs=50,
    compute_umap=False
) -> CITEpoolRun:
    """Fit the end-to-end workflow, with optional protein counts on a subset of cells."""
    from .representation import embed

    out = destination(output_dir)
    tree = fit_identity(
        data,
        out / "identity",
        protein=protein,
        resolution=resolution,
        device=device,
        seed=seed,
    )
    return embed(
        data,
        out,
        identity=tree,
        protein=protein,
        device=device,
        seed=seed,
        scvi_epochs=scvi_epochs,
        scanvi_epochs=scanvi_epochs,
        compute_umap=compute_umap,
    )
