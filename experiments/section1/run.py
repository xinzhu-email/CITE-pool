"""Run expr1, expr2 and expr3 for both the intersection and full_panel inputs."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _shared import DATA, reproduce
from citepool import WorkflowConfig, run


def train(panel, experiment, output):
    counts = DATA / "section1" / panel / f"{experiment}.h5ad"
    mask = ("--protein-mask-obsm-key", "protein_measurement_mask") if panel == "full_panel" else ()
    config = WorkflowConfig(input_h5ad=counts, output_dir=output,
                            initial_resolution=1.0, seed=2026, cytofuse_extra_args=mask)
    run(config).validate(require_protein=True)
    return config


if __name__ == "__main__":
    reproduce({"section1": train})
