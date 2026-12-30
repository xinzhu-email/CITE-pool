# CITEpool

CITEpool learns cell identities from protein measurements, refines them with RNA and transfers them to RNA-only cells. The resulting identities and selected genes guide a fixed-label scANVI model with a protein decoder.

**[CITEpool 4.1.0](https://github.com/xinzhu-email/CITE-pool/releases/tag/v4.1.0)** optimizes the PCA direction with a differentiable Otsu loss during [RNA refinement](#rna-refinement). Both `fit` and `fit_identity` enable this step by default.

> **Large data files.** The bundled example is about 82 MiB and needs no additional data. Raw study downloads can be many gigabytes. Check the [data guide](data/README.md) and available disk space before downloading.

## Run the bundled example

Download and extract the [complete example ZIP](https://github.com/xinzhu-email/CITE-pool/releases/download/v4.1.0/CITEpool_4.1.0.zip). It includes the package, the two-batch data, the four experiment scripts and the tests. Use a fresh Python 3.10 environment. From the extracted project directory run

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m pip install -c constraints.txt .
python examples/two_batch.py
```

The example includes 19,083 cells from two batches and 72 shared proteins. It removes the annotation before training and uses it only to score the final identities. The full run trains both scVI and scANVI. CUDA is selected when available. CPU runs take longer and can give different results.

The example writes to `outputs/two_batch/`. For a quick installation check, run `python -m unittest discover -s tests` from the project directory. The tests run on CPU.

To install just the Python library, use the [wheel](https://github.com/xinzhu-email/CITE-pool/releases/download/v4.1.0/citepool-4.1.0-py3-none-any.whl) from the same release. The wheel contains no datasets.

```bash
python -m pip install citepool-4.1.0-py3-none-any.whl
```

## Python API

```python
import citepool as cp

run = cp.fit("data/section1/intersection/expr1.h5ad", "outputs/my_run", resolution=1.0)
labels = run.labels                        # final identities indexed by cell ID
embedding = run.read().obsm["X_scanvi"]    # cells by latent dimensions
proteins = run.proteins()                  # predicted values in X, names in var_names
```

Each fit writes to a new or empty directory. Reopen this run with `cp.CITEpoolRun("outputs/my_run")` or its identity tree with `cp.IdentityRun("outputs/my_run/identity")`. Save a previous run elsewhere before repeating an example in the same directory.

| Function | Purpose |
| --- | --- |
| `cp.fit(data, output_dir)` | Fit identities, an RNA embedding and a protein decoder. |
| `cp.fit_identity(data, output_dir)` | Fit the protein tree and RNA classifiers. Read `.labels` for initial and refined calls, `.root_pseudomarkers` for first-round RNA scores and `.markers` for the selected genes. |
| `cp.transfer(tree, query, output_dir)` | Assign one RNA query batch using the frozen reference and query-specific adjustments. |
| `cp.embed(data, output_dir, identity=tree)` | Fit the embedding and protein decoder from fixed identities. Supply `labels` indexed by cell ID for a joint reference and query run. |

Input can be an AnnData object or an H5AD path. Supply raw counts in `X`, unique cell IDs and `obs["batch"]`. Combined inputs use `var["feature_types"]` with values `Gene Expression` and `Antibody Capture`. RNA and antibody features can share names. Keep their original names and use the feature type to distinguish them.

For a mosaic panel, `obsm["protein_measurement_mask"]` marks measured entries in antibody column order. To supply a separate antibody dataset, pass `protein=` with matching cell IDs, `obs["batch"]` and `var["feature_types"]` set to `Antibody Capture`. Query transfer uses the reference gene names.

## RNA refinement

Both `cp.fit` and `cp.fit_identity` use the following procedure at each eligible RNA node.

1. Project cells onto the first three PCs from each eligible batch. Screen the three directions with the highest mean within-batch variance using per-batch Gaussian mixtures. Select the qualifying direction with the highest mean assignment information.
2. Initialize a shared unit vector with that PCA loading. Standardize its projection separately within each supporting batch. Initialize each batch threshold at the midpoint of the two GMM groups' standardized means.
3. Optimize the direction and thresholds with [soft Otsu](src/citepool/refinement/_otsu.py). For standardized scores `z`, let `p = sigmoid(5 * (z - t))` and `pi = mean(p)`. Compute the two weighted means using `p` and `1 - p`. Minimize the equal-batch average of `1 - pi * (1 - pi) * (mean_high - mean_low)^2`. Use 50 full-batch Adam steps at 0.001 and keep the lowest-loss iterate, including initialization.
4. Refit the mixtures on the optimized projection in the initially supporting batches and reapply the initial gates. The refreshed GMM assignments supervise the local RNA classifiers, whose weights start at opposite signs of the optimized direction.
5. Apply the final GMM checks to the difference between the trained logits. The two-fold check trains fresh heads from zero against the fixed pseudo-labels. It measures consistency within the proposed split. Transfer uses the fitted reference heads.

The identity directory contains `nodes.csv` with the initial PCA screening score (`info`), initial and optimized Otsu losses, cosine similarity to the initial direction and the number of reassigned cells. Retained split checkpoints include both loadings. The learned thresholds serve only to optimize the projection. GMM posteriors determine group membership.

## Experiments

The [data guide](data/README.md) links to the source datasets. Only the two-batch example is bundled. The [four experiment scripts](experiments/README.md) start from measurements and build their own identity trees. Models and tables are created locally under `outputs/`.

The [Section 1 instructions](experiments/README.md) also show how to run the marker analyses individually.
