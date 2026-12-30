"""Transfer reference identities to Xenium RNA and predict ten proteins.

Colonic CITE-seq reference  https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE250490
SPATCH COAD  https://spatch.pku-genomics.org/#/download
Use the Xenium Prime 5K transcriptome. Adjacent-section CODEX is for evaluation only.

For antibodies.h5ad, apply log1p to all 274 reference antibody counts, then
subtract each cell's mean across those antibodies. Store the ten selected
CLR columns in X as CD8, CD20, CD3e, CD56, CD4, CD34, CD163, HLA-A, CD11c
and HLA-DR. CD8, CD3e, CD56 and HLA-A correspond to CD8a, CD3, CD56--NCAM
and HLA-A-B-C in the source data.

Raw downloads can be large. See data/README.md before downloading.
"""

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

import citepool as cp

if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1]
    data = base / "data/section4"
    out = base / "outputs/section4"
    ref = ad.read_h5ad(data / "reference.h5ad")
    query = ad.read_h5ad(data / "query.h5ad")
    adt = ad.read_h5ad(data / "antibodies.h5ad")
    if not ref.obs_names.append(query.obs_names).is_unique:
        raise ValueError("Reference and query cells need distinct, unique IDs")
    if not adt.obs_names.is_unique or set(adt.obs_names) != set(ref.obs_names):
        raise ValueError("Each reference cell must have a matching antibody profile")

    adt = adt[ref.obs_names].copy()
    adt.obs = ref.obs[["batch"]].copy()
    adt.var["feature_types"] = "Antibody Capture"
    tree = cp.fit_identity(ref, out / "identity", protein=adt, normalization="none")
    calls = cp.transfer(tree, query, out / "transfer", mode="wb90")

    # Only measured reference proteins supervise the joint decoder.
    rna = ad.concat([ref, query[:, ref.var_names]], join="inner")
    labels = pd.concat([tree.labels.pred, calls.pred])
    del adt.var["feature_types"]
    adt.layers["original_clr"] = adt.X.copy()
    adt.layers["normalized_mask"] = np.ones(adt.shape, dtype=bool)
    cp.embed(rna, out, identity=tree, labels=labels, protein=adt)
