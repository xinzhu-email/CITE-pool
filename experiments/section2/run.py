"""Train one joint model per query in data/section2/{healthy,patient,s2p2}."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _shared import DATA, reproduce
from citepool.representation import RepresentationConfig, learn_representation


def train(query, output):
    data = DATA / "section2" / query
    config = RepresentationConfig(
        rna_h5ad=data / "rna.h5ad",
        taxonomy_dir=data / "taxonomy",
        protein_target_h5ad=data / "protein.h5ad",
        output_dir=output, seed=2026,
    )
    learn_representation(config)
    return config


if __name__ == "__main__":
    reproduce({"section2": train})
