"""Train one reference and transfer to three independent RNA queries.

COMBAT (H00053, H00058, H00054 and N00023)  https://doi.org/10.5281/zenodo.6120249
COMBAT study record  https://ega-archive.org/studies/EGAS00001005493
Keenan (s2p2)  https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE210065

Large files. Prepared inputs for this section total about 174 MiB.
Raw downloads may be much larger. See data/README.md before downloading.
"""

from pathlib import Path

import anndata as ad
import pandas as pd

import citepool as cp

if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1]
    data = base / "data/section2"
    out = base / "outputs/section2"
    queries = {"healthy": "H00054", "patient": "N00023", "s2p2": "s2p2"}
    pair = ("ALIGNED_0007", "ALIGNED_0009")

    # Use the 3,000 shared genes and the reference protein assignments at r=2.
    reference = ad.read_h5ad(data / "reference.h5ad")
    shared = ad.read_h5ad(data / "healthy/reference_plus_H00054_query_rna.h5ad")
    tree = cp.fit_identity(
        shared[reference.obs_names].copy(),
        out / "reference",
        taxonomy=data / "healthy/taxonomy",
        genes=shared.var_names,
        marker_reference=reference,
        refinement_device="cpu",
    )

    for group, donor in queries.items():
        rna = ad.read_h5ad(data / group / f"reference_plus_{donor}_query_rna.h5ad")
        query = rna[~rna.obs_names.isin(reference.obs_names)]
        calls = {
            mode: cp.transfer(tree, query, out / group / mode, pair=pair, mode=mode)
            for mode in ("zero", "b50", "b90", "wb50", "wb90")
        }

        # Only wb90 supplies query identities for the joint scANVI fits.
        labels = pd.concat([tree.labels.pred, calls["wb90"].pred])
        weights = dict.fromkeys(pair, 4.0) if group == "healthy" else {}
        for seed in (2026, 2027, 2028):
            cp.embed(
                rna,
                out / group / str(seed),
                identity=tree,
                labels=labels,
                protein=reference,
                classification_leaf_weights=weights,
                seed=seed,
            )
