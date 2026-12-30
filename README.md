# CITEpool

CITEpool learns cell identities from protein measurements, refines them with RNA and transfers them to RNA-only cells. The resulting identities and selected genes guide a fixed-label scANVI model with a protein decoder.

> **Large data files.** The bundled example is about 82 MiB and needs no additional data. Prepared inputs for all four sections total about 1.50 GiB. Raw downloads can be much larger. Check the [data guide](data/README.md) and available disk space before downloading.

## Run the bundled example

Use a fresh Python 3.10 environment. From the repository root run

```bash
python -m pip install -c constraints.txt .
python examples/two_batch.py
```

The example includes 19,083 cells from two batches and 72 shared proteins. It removes the annotation before training and uses it only to score the final identities. The full run trains both scVI and scANVI. CUDA is selected when available. CPU runs take longer and can give different results.

At resolution 1.0 our CUDA run returned 13 identities, AMI 0.8171 and ARI 0.8360. The embedding has 32 dimensions and the decoder predicts 72 proteins. RNA and antibody features can share names in the combined input. Keep their original names and use the feature type to distinguish them.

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

Input can be an AnnData object or an H5AD path. Supply raw counts in `X`, unique cell IDs and `obs["batch"]`. Combined inputs use `var["feature_types"]` with values `Gene Expression` and `Antibody Capture`. For a mosaic panel, `obsm["protein_measurement_mask"]` marks measured entries in antibody column order. Alternatively, pass `protein=` with antibody counts on matching cell IDs. Query transfer uses the reference gene names.

## Experiments

The [data guide](data/README.md) links to the source datasets. Only the two-batch example is bundled. The [four experiment scripts](experiments/README.md) show the inputs, settings and model calls for the main analyses. They require the prepared study inputs.

For the reference environment set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `NUMBA_NUM_THREADS` to 1 before running Python. To run the small CPU tests use `python -m unittest discover -s tests`.
