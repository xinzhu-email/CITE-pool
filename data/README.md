# Model inputs and evaluation data

## GitHub example

This checkout includes [section1/intersection/expr1.h5ad](section1/intersection/expr1.h5ad). The other inputs are in the full reproducibility archive. Copy the four prepared section directories from that archive into this directory to run all experiments in the checkout. See the [experiment guide](../experiments/README.md).

The model entry point resolves all files relative to this bundle. Cell order is preserved within each dataset. The feature matrix in each RNA file contains counts. Each prepared training set for sections 2–4 includes `rna.h5ad`, `protein.h5ad` and `taxonomy/tables/`. The taxonomy consists of an assignment table keyed by cell barcode and a parent–child edge table. The protein matrix has the same row order as RNA. A false entry in `layers["normalized_mask"]` excludes a cell–protein pair from the reconstruction loss.

## 1. Panel benchmarks

| Input | Batches | Cells | Intersection proteins | Full panel proteins |
| --- | ---: | ---: | ---: | ---: |
| expr1 | 2 | 19,083 | 72 | 247 |
| expr2 | 3 | 28,996 | 72 | 292 |
| expr3 | 7 | 65,054 | 72 | 292 |

Each file contains RNA and ADT counts identified by `var["feature_types"]`. A gene and its antibody can share a symbol, so AnnData may warn about duplicate variable names. Keep these symbols unchanged. CITEpool distinguishes the two modalities using their feature types. The full panel uses `obsm["protein_measurement_mask"]` for observed ADTs. `obs["batch"]` supplies batches and `obs["subtype"]` supplies the evaluation labels. The predicted partition comes from the final model following RNA refinement. scIB uses the refined latent embedding and a PCA baseline computed from the same selected genes.

The scIB kBET component follows the library's eligibility rules. It skips annotations represented in only one batch or by fewer than ten cells. These labels are B.INT, CD4.TEM and CD4.TREG in expr1 and CD4.TEM in expr2 for both panels. All cells remain in the model and in the AMI and ARI calculations.

## 2. Joint reference–query learning

Each case has the same 18,399 reference cells from H00053 and H00058. The query contributes RNA only. The supplied RNA matrices contain 3,000 previously selected genes per case. The fixed reference identities come from the prepared reference taxonomy. Each query cell has an unlabeled assignment and an all-false protein mask.

| Case | Query | Query cells |
| --- | --- | ---: |
| healthy | H00054 | 10,428 |
| patient | N00023 | 16,402 |
| s2p2 | s2p2 | 11,366 |

Reference targets are log1p ADT counts centered over the 72 proteins within each cell. The separate `evaluation.h5ad` contains measured CLR values and the annotation set used in the joint-query benchmark. Scoring assigns each predicted leaf the most frequent reference label and measures accuracy on queries. Protein retention is 100 times the mean query Pearson correlation divided by the mean reference correlation from the same fit. All three models use query RNA during training.

## 3. Breast cancer cohort

The clinical input includes 64,490 cells from 26 tumors in GSE176078. The supplied refined taxonomy has 15 terminal identities. Protein supervision covers 2,223 cells and 118 proteins. The identity benchmark uses `celltype_minor`. The constant CD45 target is recorded in the protein table and excluded from averages for metrics that are undefined at zero variance.

## 4. Spatial transfer

The data combine one copy of each of the 12,529 reference cells from GSE250490 with the prepared 146,971-cell Xenium query on 5,001 matched genes. The reference prefix `refcopy00::` preserves the original barcode format. The query cohort was defined upstream by removing non-CD8T cells in Leiden cluster 4 and non-CD4T cells in cluster 0 at resolution 1. The existing RNA hierarchy provides terminal labels for 12,031 reference cells. The remaining 498 have protein measurements only as supervision. Query cells have no protein targets or identity supervision. The ten reference protein targets have equal weights.

Identity scores compare predicted leaves to `query_annotations.csv.gz` across all 146,971 query cells. The regional CODEX comparison uses `evaluation/spatial_maps.npz` with a fixed common-tissue mask. It covers 145,651 Xenium cells and 124,982 CODEX cells after excluding epithelial cells and mregDCs. The six proteins are evaluated on adjacent sections at five smoothing scales with a permutation baseline and a CODEX split-half reference. See [spatial_score.py](../experiments/_shared/spatial_score.py) for the exact calculation.
