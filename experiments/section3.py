"""Integrate breast cancer RNA from 26 donors using measured ADTs from CID3838.

Tumor atlas RNA  https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE176078
CITE-seq series  https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE199219
CID3838 antibody counts  https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM5966799

Large files. Prepared inputs for this section total about 233 MiB.
Raw downloads may be much larger. See data/README.md before downloading.
"""

from pathlib import Path

import citepool as cp

if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1]
    data = base / "data/section3"
    cp.fit(
        data / "rna.h5ad",
        base / "outputs/section3",
        protein=data / "cid3838.h5ad",
        compute_umap=True,
    )
