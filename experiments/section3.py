"""Integrate breast cancer RNA from 26 donors using measured ADTs from CID3838.

Tumor atlas RNA  https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE176078
CITE-seq series  https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE199219
CID3838 antibody counts  https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM5966799

Large files. Prepared inputs for this section total about 233 MiB.
Raw downloads may be much larger. See data/README.md before downloading.
"""

from pathlib import Path

import anndata as ad

import citepool as cp

if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1]
    data = base / "data/section3"
    rna = ad.read_h5ad(data / "rna.h5ad")
    adt = ad.read_h5ad(data / "cid3838.h5ad")

    # Match measured antibodies to the corresponding tumor cells by barcode.
    if not adt.obs_names.is_unique or not adt.obs_names.isin(rna.obs_names).all():
        raise ValueError("Each ADT barcode must identify a unique RNA cell")
    adt.obs = rna.obs.loc[adt.obs_names, ["batch"]].copy()
    if not adt.obs.batch.eq("CID3838").all():
        raise ValueError("Expected antibody counts from CID3838")
    adt.var["feature_types"] = "Antibody Capture"
    cp.fit(rna, base / "outputs/section3", protein=adt, compute_umap=True)
