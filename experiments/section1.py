"""Compare two antibody panels in the 2-, 3- and 7-batch experiments.

COMBAT (E1__HV and s1p1–s1p3)  https://doi.org/10.5281/zenodo.6120249
COMBAT study record  https://ega-archive.org/studies/EGAS00001005493
Keenan (E2__HD-4 and s2p2)  https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE210065
Hao (E3__P8 and s3p1–s3p3)  https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE164378

Large files. Prepared inputs for this section total about 918 MiB.
Raw downloads may be much larger. See data/README.md before downloading.
"""

from itertools import product
from pathlib import Path

import anndata as ad
from scvi.model import SCANVI

import citepool as cp

if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1]
    data = base / "data/section1"
    out = base / "outputs/section1"

    cases = list(product(("intersection", "full_panel"), ("expr1", "expr2", "expr3")))
    if not all((data / panel / f"{exp}.h5ad").is_file() for panel, exp in cases):
        raise FileNotFoundError(
            "See data/README.md for all six inputs or run examples/two_batch.py"
        )

    for panel, experiment in cases:
        source = data / panel / f"{experiment}.h5ad"
        for resolution in (0.1, 0.5, 1.0, 1.5):
            dest = out / panel / experiment / f"r{resolution:.1f}"
            cp.fit(source, dest, resolution=resolution)

    # Refit the 3-batch experiment without five antibodies. Keep namesake RNA genes.
    cells = ad.read_h5ad(data / "intersection/expr2.h5ad")
    held_out = ["CD19", "CD4", "CD8", "CD56", "CD14"]
    antibody = cells.var["feature_types"].eq("Antibody Capture").to_numpy()
    remove = antibody & cells.var_names.isin(held_out)
    if set(cells.var_names[remove]) != set(held_out):
        raise ValueError("Expected all five held-out antibodies in the intersection panel")
    run = cp.fit(cells[:, ~remove].copy(), out / "masked", resolution=1.0)

    # Save the masked model's identity probabilities for the zero-shot comparison.
    model = SCANVI.load(
        run.path / "representation/scanvi_model", adata=run.read(), accelerator="cpu"
    )
    model.predict(soft=True).to_csv(run.path / "probabilities.csv.gz", index_label="id")
