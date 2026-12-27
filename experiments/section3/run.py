"""Breast cancer cohort with partially measured proteins."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _shared import DATA, reproduce
from citepool.representation import RepresentationConfig, learn_representation


def train(output):
    data = DATA / "section3"
    config = RepresentationConfig(
        rna_h5ad=data / "rna.h5ad",
        taxonomy_dir=data / "taxonomy",
        protein_target_h5ad=data / "protein.h5ad",
        output_dir=output, seed=2026,
    )
    learn_representation(config)
    return config


if __name__ == "__main__":
    reproduce({"section3": train})
