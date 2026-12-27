# Reproduce the CITEpool experiments

Use the commands below from the project root after installing [requirements.txt](../requirements.txt). For a short first run, use the two-batch example included in both distributions.

```bash
python experiments/section1/run.py --case intersection/expr1
```

Expect 19,083 cells, 9 predicted identities, AMI 0.8090 and ARI 0.7704. Open `outputs/section1/intersection/expr1/metrics.csv` to see the result. The reference scores for all 11 datasets are in [results/metrics.csv](../results/metrics.csv).

## Run a section

The complete archive includes all inputs. If you start with the GitHub clone, copy the archive's `data/section1` through `data/section4` into the matching [data directory](../data/README.md) for the other runs. No paths in the scripts need editing.

| Section | Training script and command | Input under `data/` | Fits |
|---|---|---|---:|
| 1 · Panel benchmark | [`python experiments/section1/run.py`](section1/run.py) | `section1/{intersection,full_panel}/expr{1,2,3}.h5ad` | 6 |
| 2 · Joint learning | [`python experiments/section2/run.py`](section2/run.py) | `section2/{healthy,patient,s2p2}/` | 3 |
| 3 · Breast cancer | [`python experiments/section3/run.py`](section3/run.py) | `section3/` | 1 |
| 4 · Spatial transfer | [`python experiments/section4/run.py`](section4/run.py) | `section4/` | 1 |

Section 1 uses the full workflow at resolution 1.0 with protein seed 0. Only the full mosaic panel needs a measurement mask. Sections 2–4 call the representation API with `rna.h5ad`, `protein.h5ad` and `taxonomy/` from the prepared data. All runs use the package training defaults with seed 2026. The data definitions describe which observations are held out.

## Run all 11 fits

```bash
python experiments/run_all.py --check
python experiments/run_all.py
```

The first command checks the files and required Python modules without training. The second trains each model in a separate process, scores it, then generates the combined table and figures. To run one query, use `python experiments/section2/run.py --case healthy`.

Training artifacts and resolved settings go to `runs/<case>/`. Scores and predictions go to `outputs/<case>/`. Existing case folders are protected. If you already ran the short example, use `python experiments/run_all.py --run-root full/runs --output-root full/outputs` for the full run.

Compare the new `metrics.csv` with the supplied table using the `case` column. The individual case folders include per-protein metrics. Section 1 also reports scIB scores and Section 4 reports per-protein spatial agreement. Small numerical differences can occur across GPUs and software builds.
