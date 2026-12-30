# Main experiments

> **Large data files.** Each script lists its source links at the top. Download only the studies you need and allow extra disk space for preprocessing and model outputs. The scripts do not download data.

Run each script from the repository root once its [inputs](../data/README.md) are in place. Each writes to its own directory under `outputs/`. For the bundled dataset alone run `python examples/two_batch.py`.

| Command | Model runs |
| --- | --- |
| [`python experiments/section1.py`](section1.py) | Two protein panels × three batch sets × four resolutions. The separate 3-batch refit withholds five antibodies and exports class probabilities. |
| [`python experiments/section2.py`](section2.py) | Fit one reference using the r=2 protein tree. Transfer to H00054, N00023 and S2P2. Compare five adaptation modes and fit joint models for wb90 with seeds 2026–2028. |
| [`python experiments/section3.py`](section3.py) | Integrate RNA from 26 donors with protein supervision from CID3838. |
| [`python experiments/section4.py`](section4.py) | Run an RNA-only reference diagnostic. Fit a separate ten-protein reference, transfer to spatial RNA and train the joint decoder. |

In Section 2, `zero` freezes the shared classifier, `b` learns an intercept adjustment and `wb` adjusts both weights and intercept. The suffix is the minimum posterior in percent. The root pair comes from the supplied reference tree. Section 4 adapts retained sibling pairs. Both transfer experiments use measured reference proteins only.

The default identity seed is 2026 and the initial protein clustering seed is 0. The representation stage uses up to 100 scVI epochs and 50 scANVI epochs with early stopping. Section 2 runs local RNA refinement on CPU to match the original random sampling order. Scripts stop after model and prediction export.
