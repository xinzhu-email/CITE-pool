r"""Score a section 1 run with scib-metrics on CPU.

The integrated representation is the refined X_scanvi embedding. For the
pre-integration PCR baseline, normalize the selected RNA counts to 10,000 per
cell, apply log1p and compute 50 PCs using the same run's highly variable genes.
The default BioConservation and BatchCorrection scores are combined without
min-max scaling, with weights of 0.6 and 0.4 respectively.

"""
from __future__ import annotations

import argparse
import os
from pathlib import Path


from . import ROOT, CASES
CASES = tuple(case for case in CASES if case.startswith("section1/"))


def evaluate(run_root: Path, case: str) -> dict:
    import anndata as ad
    import numpy as np
    from citepool._utils.preprocessing import prepare_unintegrated_pca
    from citepool.benchmark._metrics import run_scib

    run = run_root / case / "citepool_refined"
    data = ad.read_h5ad(run / "official_scanvi_parent_set.h5ad", backed="r")
    try:
        obs = data.obs[["batch", "subtype"]].copy()
        integrated = np.asarray(data.obsm["X_scanvi"], dtype=np.float32)
    finally:
        data.file.close()
    if not obs.index.is_unique or obs.isna().any().any():
        raise ValueError(f"Expected unique cell IDs and complete batch and subtype labels in {case}")
    if not np.isfinite(integrated).all():
        raise ValueError(f"Non-finite X_scanvi values in {case}")

    pre = prepare_unintegrated_pca(
        ROOT / "data" / f"{case}.h5ad", run / "highly_variable_genes.csv", obs.index
    )
    scores, detail = run_scib(obs, pre, integrated, "X_scanvi", n_jobs=8)
    components = detail.loc["X_scanvi"].drop(["Batch correction", "Bio conservation", "Total"])
    if not np.isfinite(list(scores.values())).all():
        raise ValueError(f"Non-finite aggregate scIB score in {case}")
    return {
        "case": case,
        "n_cells": len(obs),
        "scib_batch": scores["Batch"],
        "scib_bio": scores["Bio"],
        "scib_total": scores["Total"],
        **components.to_dict(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Destination CSV file")
    parser.add_argument("--case", choices=CASES, required=True, action="append",
                        help="Repeat to score multiple runs in the same CSV")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ.setdefault("NUMBA_NUM_THREADS", "8")
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    import pandas as pd

    rows = [evaluate(args.run_root.expanduser(), case) for case in dict.fromkeys(args.case)]
    summary = pd.DataFrame(rows)
    output = args.output.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output, index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
