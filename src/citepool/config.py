"""Configuration for protein identities and fixed-label learning."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ProteinIdentityConfig:
    """Inputs for label-free protein alignment and the uncut marker tree."""

    input_h5ad: Path
    output_dir: Path
    batch_key: str = "batch"
    batches: tuple[str, ...] | None = None
    normalization: str = "clr"
    initial_resolution: float = 1.0
    seed: int = 0
    device: str = "auto"
    force_fit: bool = False
    extra_args: tuple[str, ...] = ()
    primary_readout: str = "taxonomy"


@dataclass(frozen=True)
class RepresentationConfig:
    """Settings for fixed-identity scANVI and the protein decoder."""

    rna_h5ad: Path | None
    taxonomy_dir: Path | None  # None for fixed-cluster embedding
    output_dir: Path
    protein_target_h5ad: Path | None = None
    n_hvg: int = 3000
    # ``batch_aware`` is the historical Scanpy/Seurat-v3 selection.  The
    # reference-only transfer ablation uses ``stable_per_batch`` to prioritize
    # genes that are independently variable in every reference batch.
    hvg_selection_method: str = "batch_aware"
    gene_min_cells: int = 20
    n_latent: int = 32
    scvi_epochs: int = 100
    scanvi_epochs: int = 50
    batch_size: int = 1024
    classification_ratio: float = 50.0
    # Optional per-leaf multipliers for the official SCANVI classifier loss.
    classification_leaf_weights: dict[str, float] = field(default_factory=dict)
    parent_set_ratio: float = 0.0
    protein_ratio: float = 5.0
    # Components inside the auxiliary protein objective.  The historical
    # baseline is recovered by point=1 and distribution=0.
    protein_point_loss: str = "smooth_l1"
    protein_point_loss_ratio: float = 1.0
    protein_distribution_loss_ratio: float = 0.0
    # Optional balancing for continuous protein regression.
    protein_variance_normalize: bool = False
    protein_celltype_sqrt_balance: bool = False
    protein_variance_epsilon: float = 1e-4
    # Optional explicit per-marker multipliers applied after variance scaling.
    protein_marker_weights: dict[str, float] = field(default_factory=dict)
    protein_hidden_dim: int = 256
    # When enabled, each protein gets its own latent -> hidden -> 1 head.
    protein_independent_heads: bool = False
    # Large full-query runs can export latent/protein predictions immediately;
    # UMAP is then run separately on the query-only latent matrix.
    compute_umap: bool = False
    supervision_node_key: str = "fixed_cluster"
    supervision_kind_key: str = "assigned_node_kind"
    # Use CytoFUSE's resolution-aware coarse-to-fine relations as additional
    # parent-set supervision.  This is deliberately separate from the main
    # final-label readout, so the taxonomy merge labels remain reproducible.
    use_resolution_atlas_parent_sets: bool = False
    # Disable cluster/atlas supervision while preserving the model label universe.
    use_label_supervision: bool = True
    seed: int = 2026
    accelerator: str = "gpu"
    devices: int | str = 1
    early_stopping: bool = True
