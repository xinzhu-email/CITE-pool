# Main experiments

> **Large data files.** Each script lists its source links at the top. Download only the studies you need and allow extra disk space for preprocessing and model outputs. The scripts do not download data.

Run each script from the repository root once its [inputs](../data/README.md) are in place. Each writes to its own directory under `outputs/`. For the bundled dataset alone run `python examples/two_batch.py`.

| Command | Model runs |
| --- | --- |
| [`python experiments/section1.py`](section1.py) | Fit both protein panels at four resolutions in each batch set. Compute full-panel identity markers for Figure 2d, terminal pseudo-marker distributions for Figure 2e and the full-panel antibody holdout for Figure 2f. |
| [`python experiments/section2.py`](section2.py) | Learn the reference tree at resolution 2.0 from 191 measured antibodies. Train RNA classifiers and transfer to H00054, N00023 and s2p2 separately. Train the joint models for 72 shared antibodies with seeds 2026–2028. |
| [`python experiments/section3.py`](section3.py) | Match CID3838 antibodies by cell ID, integrate RNA from 26 breast tumors and compute the UMAP. |
| [`python experiments/section4.py`](section4.py) | Train on the colonic reference, transfer identities to Xenium RNA and fit a joint embedding and ten-protein decoder. |

Both transfer experiments keep the reference classifier fixed. For each retained RNA split, CITEpool can learn a query adjustment between its two branches. If a correction cannot be fitted, the shared scores are retained. Only reference cells provide protein targets.

Section 2 compares `zero` (no adjustment), `b50`, `b90` (intercept), `wb50` and `wb90` (weights and intercept). The suffix gives the minimum posterior in percent. Both joint training workflows use `wb90`. Section 2 runs local RNA refinement on CPU.

The default identity seed is 2026 and the initial protein clustering seed is 0. The representation stage uses up to 100 scVI epochs and 50 scANVI epochs with early stopping.

## Figure 2d

Run `python experiments/section1.py --figure-2d-only` with `data/section1/full_panel/expr3.h5ad`. The 7-batch model learns identities from the full mosaic protein panel at resolution 1.5. The RNA classifier ranks expressed marker genes by the effective weight averaged across batches.

Use `markers_by_identity.csv` in `outputs/section1/figure_2d/` for the standalone run or `outputs/section1/full_panel/expr3/r1.5/identity/` for the full run. The table includes each gene's rank, expression and detection fraction.

## Figure 2e

Run `python experiments/section1.py --figure-2e-only` with `data/section1/intersection/expr3.h5ad`. This trains the 7-batch identity model at resolution 1.5. The full Section 1 script uses its corresponding fit for the same calculation.

For each terminal identity, use the RNA logit from its own classifier. An unsplit root is compared with all other cells. A refined leaf is compared with the other branch of its immediate parent, including any descendants. The histograms use log10 odds of the sigmoid score. AUROC measures agreement with the model's own final assignments. Subtypes provide display names only.

The script writes `figure_2e.csv` and `figure_2e_histograms.csv` for all terminal identities under `outputs/section1/figure_2e/` in the standalone run or `outputs/section1/intersection/expr3/r1.5/identity/` in the full run.

## Figure 2f

Run `python experiments/section1.py --figure-2f-only` with `data/section1/full_panel/expr2.h5ad` to skip the 24 panel fits.

The 3-batch full-panel experiment removes CD19, CD4, CD8, CD56 and CD14 from both antibody counts and the measurement mask before fitting identities at resolution 1.0. Same-named RNA genes remain available. Each first-round RNA classifier produces an independent sigmoid score across all cells. After fitting, we name each root by its most frequent broad subtype. For each target, we take the maximum across roots with that name. Local sibling scores and scANVI outputs do not enter this calculation.

The folder `outputs/section1/masked/` contains `root_mapping.csv`, per-cell `pseudo_markers.csv.gz` and the four point estimates per antibody in `figure_2f.csv`. For evaluation, CLR normalization centers each cell over its measured antibodies in the original full panel. Each marker is scored only on cells with a measurement for that marker. The same annotations supply the root names and the AUROC targets.
