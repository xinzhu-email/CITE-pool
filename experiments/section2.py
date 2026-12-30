"""Train one reference and transfer to three independent RNA queries.

COMBAT (H00053, H00058, H00054 and N00023)  https://doi.org/10.5281/zenodo.6120249
COMBAT study record  https://ega-archive.org/studies/EGAS00001005493
Keenan (s2p2)  https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE210065

Large files. See data/README.md before downloading the source datasets.
"""

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

import citepool as cp
from citepool.classifier import select

if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1]
    data = base / "data/section2"
    out = base / "outputs/section2"
    queries = {"healthy": "H00054", "patient": "N00023", "s2p2": "s2p2"}

    # Learn the protein tree from all 191 ADTs and fit RNA heads on shared genes.
    reference = ad.read_h5ad(data / "reference.h5ad")
    adt = reference[:, reference.var.feature_types.eq("Antibody Capture")].copy()
    if adt.n_vars != 191:
        raise ValueError("Reference identity training requires all 191 COMBAT antibodies")
    ref_rna = reference[:, reference.var.feature_types.eq("Gene Expression")]
    shared = ref_rna.var_names
    for donor in queries.values():
        query = ad.read_h5ad(data / f"{donor}.h5ad", backed="r")
        shared = shared.intersection(query.var_names, sort=False)
        query.file.close()
    # Only feature names are shared across cohorts. Select genes on reference cells.
    genes = select(ref_rna[:, shared], np.ones(ref_rna.n_obs, bool), n_genes=3000)
    ref = ref_rna[:, genes].copy()
    tree = cp.fit_identity(
        ref,
        out / "reference",
        protein=adt,
        resolution=2.0,
        genes=genes,
        marker_reference=ref_rna,
        refinement_device="cpu",
    )

    # Predict the 72 shared antibodies in the order of the bundled panel.
    example = ad.read_h5ad(base / "data/section1/intersection/expr1.h5ad", backed="r")
    panel = example.var_names[example.var.feature_types.eq("Antibody Capture")]
    example.file.close()
    targets = adt[:, panel].copy()

    for group, donor in queries.items():
        query = ad.read_h5ad(data / f"{donor}.h5ad")[:, genes].copy()
        if not query.obs.batch.eq(donor).all() or query.obs_names.isin(ref.obs_names).any():
            raise ValueError(f"Check query batch and cell IDs for {donor}")
        # Adapt each retained sibling pair in the newly trained reference tree.
        calls = {
            mode: cp.transfer(tree, query, out / group / mode, mode=mode)
            for mode in ("zero", "b50", "b90", "wb50", "wb90")
        }

        # Only wb90 supplies query identities for the joint scANVI fits.
        rna = ad.concat([ref, query])
        labels = pd.concat([tree.labels.pred, calls["wb90"].pred])
        for seed in (2026, 2027, 2028):
            cp.embed(
                rna,
                out / group / str(seed),
                identity=tree,
                labels=labels,
                protein=targets,
                seed=seed,
            )
