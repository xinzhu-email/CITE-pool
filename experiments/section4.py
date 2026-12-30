"""Transfer reference identities to spatial RNA and predict ten proteins.

Colonic CITE-seq reference  https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE250490
SPATCH COAD  https://spatch.pku-genomics.org/#/download
Select Xenium Prime 5K RNA for transfer. Adjacent-section CODEX is for evaluation only.

Large files. Prepared inputs for this section total about 213 MiB.
Raw downloads may be much larger. See data/README.md before downloading.
"""

from pathlib import Path

import anndata as ad
import pandas as pd

import citepool as cp

if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1]
    data = base / "data/section4/input"
    out = base / "outputs/section4"
    rna = ad.read_h5ad(data / "rna_refrep_plus_r1clean_query.h5ad")
    protein = ad.read_h5ad(data / "protein_refrep_rawclr_r1clean_query_masked.h5ad")

    # Fit once per reference cell. The RNA-only diagnostic pools all donors.
    ref = rna[rna.obs_names.str.startswith("refcopy00::")].copy()
    cp.fit_identity(ref, out / "rna_only", rna_only=True)

    # Use the original reference batches and already normalized ADTs.
    observed = protein[ref.obs_names]
    ref.obs["batch"] = observed.obs["batch"].to_numpy(str)
    adt = ad.AnnData(
        X=observed.layers["original_clr"].copy(),
        obs=ref.obs[["batch"]].copy(),
        var=pd.DataFrame({"feature_types": "Antibody Capture"}, index=protein.var_names),
    )
    tree = cp.fit_identity(ref, out / "identity", protein=adt, normalization="none")
    query = rna[rna.obs_names.str.startswith("spatial::")]
    calls = cp.transfer(tree, query, out / "transfer", mode="wb90")

    # Reuse each reference label across the 12 copies supplied for joint training.
    fixed = pd.concat([tree.labels.pred, calls.pred])
    ids = rna.obs_names.str.replace(r"^refcopy\d+::", "refcopy00::", regex=True)
    labels = pd.Series(fixed.loc[ids].to_numpy(), index=rna.obs_names)
    target = protein[protein.obs.is_reference].copy()
    target.obs = rna.obs.loc[target.obs_names, ["batch"]].copy()
    cp.embed(rna, out, identity=tree, labels=labels, protein=target)
