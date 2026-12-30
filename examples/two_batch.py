"""Train CITEpool on the two bundled batches and evaluate the final identities."""

from pathlib import Path

import anndata as ad
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

import citepool as cp

if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1]
    data = ad.read_h5ad(base / "data/section1/intersection/expr1.h5ad")
    truth = data.obs.pop("subtype")
    run = cp.fit(data, base / "outputs/two_batch", resolution=1.0)

    labels = run.labels.loc[truth.index]
    result = run.read()
    print(f"{len(labels):,} cells, {labels.nunique()} identities")
    print(f"AMI = {adjusted_mutual_info_score(truth, labels):.4f}")
    print(f"ARI = {adjusted_rand_score(truth, labels):.4f}")
    print("RNA embedding", result.obsm["X_scanvi"].shape)
    print("Predicted proteins", result.obsm["protein_prediction"].shape)
    print("Results saved to", run.path)
