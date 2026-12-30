"""SCANVI training with native classification, parent constraints and protein decoding."""

from __future__ import annotations

import json
import time

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scvi
from scipy import sparse
import torch
import torch.nn.functional as F

from scvi.data.fields import ObsmField
from scvi.model import SCVI
from scvi import REGISTRY_KEYS
from scvi.train import SemiSupervisedTrainingPlan

from .. import __version__
from ..config import RepresentationConfig as TrainingConfig


UNKNOWN = "Unknown"
PARENT_MASK_KEY = "parent_leaf_mask"
PROTEIN_TARGET_KEY = "protein_target"
PROTEIN_MASK_KEY = "protein_target_mask"
PROTEIN_LOSS_WEIGHT_KEY = "protein_loss_weight"
PARENT_SET_ACTIVE_KEY = "parent_set_active"


class IndependentProteinDecoder(torch.nn.Module):
    """One compact nonlinear regression head per protein."""

    def __init__(self, n_latent: int, hidden_dim: int, n_proteins: int):
        super().__init__()
        self.heads = torch.nn.ModuleList([
            torch.nn.Sequential(
                torch.nn.Linear(n_latent, hidden_dim),
                torch.nn.GELU(),
                torch.nn.Linear(hidden_dim, 1),
            )
            for _ in range(n_proteins)
        ])

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return torch.cat([head(latent) for head in self.heads], dim=-1)


class ParentSetTrainingPlan(SemiSupervisedTrainingPlan):
    """Official SCANVI plan plus parent-set and auxiliary protein losses."""

    def __init__(
        self,
        module,
        n_classes: int,
        *,
        parent_set_ratio: float = 50.0,
        parent_mask_key: str = PARENT_MASK_KEY,
        parent_set_active_key: str = PARENT_SET_ACTIVE_KEY,
        classification_ratio: float = 50.0,
        classification_leaf_weights: list[float] | None = None,
        protein_ratio: float = 0.15,
        protein_point_loss: str = "smooth_l1",
        protein_point_loss_ratio: float = 1.0,
        protein_distribution_loss_ratio: float = 0.0,
        protein_target_key: str = PROTEIN_TARGET_KEY,
        protein_mask_key: str = PROTEIN_MASK_KEY,
        protein_loss_weight_key: str = PROTEIN_LOSS_WEIGHT_KEY,
        **kwargs,
    ):
        super().__init__(module, n_classes, classification_ratio=classification_ratio, **kwargs)
        self.classification_ratio = float(classification_ratio)
        self.parent_set_ratio = float(parent_set_ratio)
        self.parent_mask_key = parent_mask_key
        self.parent_set_active_key = parent_set_active_key
        weights = (
            torch.ones(n_classes, dtype=torch.float32)
            if classification_leaf_weights is None
            else torch.as_tensor(classification_leaf_weights, dtype=torch.float32)
        )
        if len(weights) != n_classes or torch.any(~torch.isfinite(weights)) or torch.any(weights < 1):
            raise ValueError("classification_leaf_weights must contain one finite value >= 1 per class")
        self.register_buffer("classification_leaf_weights", weights)
        self.protein_ratio = float(protein_ratio)
        if protein_point_loss not in {"smooth_l1", "mse"}:
            raise ValueError(
                "protein_point_loss must be 'smooth_l1' or 'mse', got "
                f"{protein_point_loss!r}"
            )
        self.protein_point_loss = protein_point_loss
        self.protein_point_loss_ratio = float(protein_point_loss_ratio)
        self.protein_distribution_loss_ratio = float(
            protein_distribution_loss_ratio
        )
        self.protein_target_key = protein_target_key
        self.protein_mask_key = protein_mask_key
        self.protein_loss_weight_key = protein_loss_weight_key

    def training_step(self, batch, batch_idx):
        """Run the official loss and append the two stable auxiliary losses."""

        if isinstance(batch, dict):
            full_dataset = labelled_dataset = batch
        elif len(batch) == 2:
            full_dataset, labelled_dataset = batch[0], batch[1]
        else:
            full_dataset, labelled_dataset = batch, None

        if "kl_weight" in self.loss_kwargs:
            self.loss_kwargs.update({"kl_weight": self.kl_weight})
        loss_kwargs = {"labelled_tensors": labelled_dataset, **self.loss_kwargs}
        inference_outputs, _, loss_output = self.forward(
            full_dataset, loss_kwargs=loss_kwargs
        )
        loss = loss_output.loss

        # The official objective already includes the ordinary classification
        # loss. Add only (weight - 1) so the requested multiplier is exact.
        weighted_classifier_remainder = loss * 0.0
        if labelled_dataset is not None and torch.any(self.classification_leaf_weights > 1):
            labelled_inference_for_weight = self.module.inference(
                **self.module._get_inference_input(labelled_dataset)
            )
            weighted_labels = labelled_dataset[REGISTRY_KEYS.LABELS_KEY].reshape(-1).long()
            classifier_output = self.module.classifier(labelled_inference_for_weight["z"])
            if self.module.classifier.logits:
                log_probability = F.log_softmax(classifier_output, dim=-1)
            else:
                log_probability = torch.log(classifier_output.clamp_min(1e-8))
            per_cell_nll = F.nll_loss(log_probability, weighted_labels, reduction="none")
            remainder = self.classification_leaf_weights[weighted_labels] - 1.0
            weighted_classifier_remainder = (per_cell_nll * remainder).mean()
            loss = loss + self.classification_ratio * weighted_classifier_remainder

        allowed = full_dataset[self.parent_mask_key].bool()
        parent_set_active = full_dataset[self.parent_set_active_key].bool().reshape(-1)
        allowed_count = allowed.sum(dim=-1)
        # A true atlas parent with one surviving classifier descendant still
        # needs a one-class likelihood.  Terminal leaves are excluded via the
        # explicit parent-set activity flag and remain under the official
        # SCANVI classification loss.
        partial = (
            parent_set_active
            & (allowed_count >= 1)
            & (allowed_count < allowed.shape[-1])
        )
        if partial.any():
            classifier_output = self.module.classifier(inference_outputs["z"])
            if self.module.classifier.logits:
                log_probability = F.log_softmax(classifier_output, dim=-1)
            else:
                log_probability = torch.log(classifier_output.clamp_min(1e-8))
            allowed_log_probability = log_probability[partial].masked_fill(
                ~allowed[partial], -torch.inf
            )
            parent_set_loss = -torch.logsumexp(
                allowed_log_probability, dim=-1
            ).mean()
            loss = loss + self.parent_set_ratio * parent_set_loss
        else:
            parent_set_loss = loss * 0.0

        if hasattr(self.module, "protein_decoder"):
            protein_prediction = self.module.protein_decoder(inference_outputs["z"])
            protein_target = full_dataset[self.protein_target_key]
            protein_mask = full_dataset[self.protein_mask_key].bool()
            protein_loss_weight = full_dataset[self.protein_loss_weight_key]
            if self.protein_point_loss == "mse":
                raw_protein_loss = F.mse_loss(
                    protein_prediction, protein_target, reduction="none"
                )
            else:
                raw_protein_loss = F.smooth_l1_loss(
                    protein_prediction, protein_target, reduction="none"
                )
            effective_weight = protein_loss_weight * protein_mask
            protein_point_loss = (
                (raw_protein_loss * effective_weight).sum()
                / effective_weight.sum().clamp_min(1e-8)
            )
            # Empirical 1-Wasserstein distance between prediction and target.
            # It is evaluated separately inside every experimental batch so
            # technical offsets cannot be satisfied by moving one batch onto
            # another.  Sorting is differentiable with respect to its values;
            # no positive/negative threshold or parametric peak model is used.
            if self.protein_distribution_loss_ratio > 0:
                distribution_terms = []
                batch_codes = full_dataset[REGISTRY_KEYS.BATCH_KEY].reshape(-1)
                for batch_code in torch.unique(batch_codes):
                    in_batch = batch_codes == batch_code
                    for protein_index in range(protein_prediction.shape[1]):
                        valid = in_batch & protein_mask[:, protein_index]
                        if valid.sum() < 2:
                            continue
                        predicted_quantiles = torch.sort(
                            protein_prediction[valid, protein_index]
                        ).values
                        target_quantiles = torch.sort(
                            protein_target[valid, protein_index]
                        ).values
                        distribution_terms.append(
                            torch.abs(predicted_quantiles - target_quantiles).mean()
                        )
                if distribution_terms:
                    protein_distribution_loss = torch.stack(
                        distribution_terms
                    ).mean()
                else:
                    protein_distribution_loss = loss * 0.0
            else:
                protein_distribution_loss = loss * 0.0
            protein_loss = (
                self.protein_point_loss_ratio * protein_point_loss
                + self.protein_distribution_loss_ratio
                * protein_distribution_loss
            )
            loss = loss + self.protein_ratio * protein_loss
        else:
            protein_loss = loss * 0.0
            protein_point_loss = loss * 0.0
            protein_distribution_loss = loss * 0.0

        batch_size = loss_output.n_obs_minibatch
        self.log(
            "train_loss", loss, on_epoch=True, batch_size=batch_size, prog_bar=True
        )
        self.log(
            "train_parent_set_loss", parent_set_loss,
            on_epoch=True, batch_size=batch_size,
        )
        self.log(
            "train_weighted_classifier_remainder", weighted_classifier_remainder,
            on_epoch=True, batch_size=batch_size,
        )
        self.log(
            "train_protein_loss", protein_loss,
            on_epoch=True, batch_size=batch_size,
        )
        self.log(
            "train_protein_point_loss", protein_point_loss,
            on_epoch=True, batch_size=batch_size,
        )
        self.log(
            "train_protein_distribution_loss", protein_distribution_loss,
            on_epoch=True, batch_size=batch_size,
        )
        self.compute_and_log_metrics(loss_output, self.train_metrics, "train")
        return loss


def _load_training_data(config: TrainingConfig, fixed_data: ad.AnnData):
    # Each completed cluster is a terminal label. There are no unresolved
    # parent sets, unlabeled cells, or atlas constraints to infer here.
    data = fixed_data
    cells = data.obs[["batch", "fixed_cluster"]].copy()
    cells[config.supervision_kind_key] = "leaf"
    labels = pd.Categorical(cells["fixed_cluster"])
    leaves = labels.categories.tolist()
    allowed_mask = np.zeros((data.n_obs, len(leaves)), dtype=np.float32)
    allowed_mask[np.arange(data.n_obs), labels.codes] = 1
    atlas_parent_supervision = np.zeros(data.n_obs, dtype=bool)

    feature = data.var["feature_types"].astype(str).eq("Gene Expression").to_numpy()
    data = data[:, feature].copy()
    data.X = (
        data.X.tocsr().astype(np.float32)
        if sparse.issparse(data.X)
        else sparse.csr_matrix(data.X, dtype=np.float32)
    )
    data.layers["counts"] = data.X.copy()
    data.obs["batch"] = cells["batch"].astype(str).to_numpy()
    data.obs["known_supervision_node"] = cells[
        config.supervision_node_key
    ].astype(str).to_numpy()
    data.obs["resolution_atlas_parent_supervision"] = atlas_parent_supervision
    supervision_kind = cells[config.supervision_kind_key].astype(str)
    terminal = supervision_kind.eq("leaf").to_numpy()
    fully_unlabeled = supervision_kind.eq("unlabeled").to_numpy()
    assignment_level = np.select(
        [terminal, fully_unlabeled],
        ["terminal_leaf", "fully_unlabeled"],
        default="partial_parent",
    )
    data.obs["assignment_level"] = pd.Categorical(assignment_level)
    data.obsm[PARENT_SET_ACTIVE_KEY] = (
        (assignment_level == "partial_parent").astype(np.float32)[:, None]
    )
    observed = np.full(data.n_obs, UNKNOWN, dtype=object)
    observed[terminal] = cells.loc[
        terminal, config.supervision_node_key
    ].astype(str).to_numpy()
    data.obs["scanvi_label"] = pd.Categorical(observed)
    data.obsm[PARENT_MASK_KEY] = allowed_mask

    if not config.use_label_supervision:
        # Preserve SCANVI's non-empty label universe so the same architecture
        # remains constructible.  The CLI ablation sets all label-dependent
        # loss weights to zero; the protein target and RNA input are unchanged.
        terminal = np.zeros(data.n_obs, dtype=bool)
        assignment_level = np.full(
            data.n_obs, "fully_unlabeled", dtype=object
        )
        data.obs["assignment_level"] = pd.Categorical(assignment_level)
        data.obsm[PARENT_SET_ACTIVE_KEY] = np.zeros(
            (data.n_obs, 1), dtype=np.float32
        )
        allowed_mask = np.ones(
            (data.n_obs, len(leaves)), dtype=np.float32
        )
        data.obsm[PARENT_MASK_KEY] = allowed_mask

    protein_names: list[str] = []
    protein_values = np.zeros((data.n_obs, 0), dtype=np.float32)
    protein_mask = np.zeros((data.n_obs, 0), dtype=np.float32)
    if config.protein_target_h5ad is not None:
        protein = ad.read_h5ad(config.protein_target_h5ad)
        if not data.obs_names.astype(str).equals(protein.obs_names.astype(str)):
            raise ValueError("RNA and protein-target cell orders differ")
        if "normalized_mask" not in protein.layers:
            raise KeyError("protein target requires layers['normalized_mask']")
        protein_values = np.asarray(protein.X, dtype=np.float32)
        protein_mask = np.asarray(protein.layers["normalized_mask"], dtype=np.float32)
        protein_names = protein.var_names.astype(str).tolist()
        protein_loss_weight = np.ones_like(protein_values, dtype=np.float32)
        supervised = protein_mask.astype(bool)
        protein_variance = np.ones(len(protein_names), dtype=np.float32)
        if config.protein_variance_normalize:
            for protein_index in range(len(protein_names)):
                valid = supervised[:, protein_index]
                if valid.any():
                    protein_variance[protein_index] = np.var(
                        protein_values[valid, protein_index], dtype=np.float64
                    )
            protein_variance = np.maximum(
                protein_variance, float(config.protein_variance_epsilon)
            )
            protein_loss_weight *= (1.0 / protein_variance)[None, :]

        unknown_weight_names = sorted(
            set(config.protein_marker_weights).difference(protein_names)
        )
        if unknown_weight_names:
            raise ValueError(
                f"protein_marker_weights contains unknown markers: {unknown_weight_names}"
            )
        manual_marker_weight = np.asarray(
            [float(config.protein_marker_weights.get(name, 1.0)) for name in protein_names],
            dtype=np.float32,
        )
        if np.any(~np.isfinite(manual_marker_weight)) or np.any(manual_marker_weight <= 0):
            raise ValueError("all protein_marker_weights must be finite and positive")
        protein_loss_weight *= manual_marker_weight[None, :]

        cell_weight = np.ones(data.n_obs, dtype=np.float32)
        cell_weight_table = pd.DataFrame()
        if config.protein_celltype_sqrt_balance:
            supervised_cell = supervised.any(axis=1)
            supervision_label = cells[config.supervision_node_key].astype(str).to_numpy()
            counts = pd.Series(supervision_label[supervised_cell]).value_counts()
            raw_type_weight = 1.0 / np.sqrt(counts.astype(float))
            for label, weight in raw_type_weight.items():
                cell_weight[supervised_cell & (supervision_label == label)] = weight
            cell_weight[supervised_cell] /= cell_weight[supervised_cell].mean()
            cell_weight_table = pd.DataFrame({
                "cell_type": counts.index.astype(str),
                "n_supervised_cells": counts.to_numpy(dtype=int),
                "sqrt_balance_weight": [
                    float(cell_weight[
                        supervised_cell & (supervision_label == label)
                    ][0])
                    for label in counts.index
                ],
            })
        protein_loss_weight *= cell_weight[:, None]
        data.obsm[PROTEIN_TARGET_KEY] = protein_values
        data.obsm[PROTEIN_MASK_KEY] = protein_mask
        data.obsm[PROTEIN_LOSS_WEIGHT_KEY] = protein_loss_weight
        data.uns["protein_loss_variance"] = protein_variance
        data.uns["protein_loss_manual_marker_weight"] = manual_marker_weight
        data.uns["protein_loss_celltype_weights"] = cell_weight_table.to_dict("list")
    return (
        data, cells, leaves, allowed_mask, terminal, assignment_level,
        protein_names, protein_values, protein_mask,
    )


def train_parent_set_scanvi(
    config: TrainingConfig, *, fixed_data: ad.AnnData
) -> dict[str, object]:
    """Train scVI, then scANVI with fixed labels and a protein decoder."""

    config.output_dir.mkdir(parents=True, exist_ok=True)
    scvi.settings.seed = config.seed
    started = time.perf_counter()
    (
        data, _, leaves, allowed_mask, terminal, assignment_level,
        protein_names, protein_values, protein_mask,
    ) = _load_training_data(config, fixed_data)
    input_umap = (
        np.asarray(data.obsm["X_umap"], dtype=np.float32).copy()
        if "X_umap" in data.obsm else None
    )

    sc.pp.filter_genes(data, min_cells=config.gene_min_cells)
    if config.n_hvg >= data.n_vars:
        data.var["highly_variable"] = True
    elif config.hvg_selection_method == "batch_aware":
        sc.pp.highly_variable_genes(
            data, layer="counts", flavor="seurat_v3", n_top_genes=config.n_hvg,
            batch_key="batch", span=0.5, subset=False,
        )
    elif config.hvg_selection_method == "stable_per_batch":
        batch_values = data.obs["batch"].astype(str)
        batch_names = sorted(batch_values.unique())
        if len(batch_names) < 2:
            raise ValueError("stable_per_batch HVG selection requires >=2 batches")
        selected_by_batch = []
        ranks_by_batch = []
        for batch_name in batch_names:
            one_batch = data[batch_values.eq(batch_name).to_numpy()].copy()
            sc.pp.highly_variable_genes(
                one_batch, layer="counts", flavor="seurat_v3",
                n_top_genes=config.n_hvg, span=0.5, subset=False,
            )
            selected_by_batch.append(
                one_batch.var["highly_variable"].to_numpy(dtype=bool)
            )
            ranks_by_batch.append(
                one_batch.var["highly_variable_rank"].to_numpy(dtype=float)
            )
        selected_matrix = np.stack(selected_by_batch, axis=1)
        rank_matrix = np.stack(ranks_by_batch, axis=1)
        n_selected_batches = selected_matrix.sum(axis=1)
        selected_ranks = np.where(selected_matrix, rank_matrix, 0.0)
        has_candidate_rank = n_selected_batches > 0
        worst_selected_rank = np.full(data.n_vars, np.inf, dtype=float)
        mean_selected_rank = np.full(data.n_vars, np.inf, dtype=float)
        worst_selected_rank[has_candidate_rank] = np.where(
            selected_matrix[has_candidate_rank],
            rank_matrix[has_candidate_rank],
            -np.inf,
        ).max(axis=1)
        mean_selected_rank[has_candidate_rank] = (
            selected_ranks[has_candidate_rank].sum(axis=1)
            / n_selected_batches[has_candidate_rank]
        )
        order = np.lexsort((mean_selected_rank, worst_selected_rank, -n_selected_batches))
        chosen = order[: config.n_hvg]
        data.var["highly_variable"] = False
        data.var.iloc[chosen, data.var.columns.get_loc("highly_variable")] = True
        data.var["highly_variable_nbatches"] = n_selected_batches
        data.var["highly_variable_rank"] = np.nan
        data.var.iloc[
            chosen, data.var.columns.get_loc("highly_variable_rank")
        ] = np.arange(config.n_hvg, dtype=float)
        data.var["stable_hvg_worst_batch_rank"] = worst_selected_rank
        data.var["stable_hvg_mean_batch_rank"] = mean_selected_rank
    else:
        raise ValueError(
            "hvg_selection_method must be 'batch_aware' or "
            f"'stable_per_batch', got {config.hvg_selection_method!r}"
        )
    hvg = data.var["highly_variable"].to_numpy()
    pd.Series(data.var_names[hvg].astype(str), name="gene").to_csv(
        config.output_dir / "highly_variable_genes.csv", index=False
    )
    data = data[:, hvg].copy()

    SCVI.setup_anndata(
        data, layer="counts", batch_key="batch", labels_key="scanvi_label"
    )
    manager = SCVI._get_most_recent_anndata_manager(data, required=True)
    custom_fields = [
        ObsmField(PARENT_MASK_KEY, PARENT_MASK_KEY),
        ObsmField(PARENT_SET_ACTIVE_KEY, PARENT_SET_ACTIVE_KEY),
    ]
    if protein_names:
        custom_fields.extend([
            ObsmField(PROTEIN_TARGET_KEY, PROTEIN_TARGET_KEY),
            ObsmField(PROTEIN_MASK_KEY, PROTEIN_MASK_KEY),
            ObsmField(PROTEIN_LOSS_WEIGHT_KEY, PROTEIN_LOSS_WEIGHT_KEY),
        ])
    manager.register_new_fields(custom_fields)
    vae = SCVI(data, n_latent=config.n_latent, gene_likelihood="nb")
    vae.train(
        max_epochs=config.scvi_epochs,
        early_stopping=config.early_stopping,
        accelerator=config.accelerator,
        devices=config.devices,
        batch_size=config.batch_size,
    )
    model = scvi.model.SCANVI.from_scvi_model(
        vae, unlabeled_category=UNKNOWN, labels_key="scanvi_label"
    )
    missing_fields = [
        field for field in custom_fields
        if field.registry_key not in model.adata_manager.data_registry
    ]
    if missing_fields:
        model.adata_manager.register_new_fields(missing_fields)
    if protein_names:
        if config.protein_independent_heads:
            model.module.protein_decoder = IndependentProteinDecoder(
                config.n_latent, config.protein_hidden_dim, len(protein_names)
            )
        else:
            model.module.protein_decoder = torch.nn.Sequential(
                torch.nn.Linear(config.n_latent, config.protein_hidden_dim),
                torch.nn.GELU(),
                torch.nn.Linear(config.protein_hidden_dim, len(protein_names)),
            )
    model._training_plan_cls = ParentSetTrainingPlan
    unknown_class_weights = sorted(
        set(config.classification_leaf_weights).difference(leaves)
    )
    if unknown_class_weights:
        raise ValueError(
            f"classification_leaf_weights contains unknown leaves: {unknown_class_weights}"
        )
    classification_leaf_weights = [
        float(config.classification_leaf_weights.get(leaf, 1.0)) for leaf in leaves
    ]
    if any((not np.isfinite(weight)) or weight < 1 for weight in classification_leaf_weights):
        raise ValueError("all classification_leaf_weights must be finite and >= 1")
    model.train(
        max_epochs=config.scanvi_epochs,
        early_stopping=config.early_stopping,
        accelerator=config.accelerator,
        devices=config.devices,
        batch_size=config.batch_size,
        plan_kwargs={
            "classification_ratio": config.classification_ratio,
            "classification_leaf_weights": classification_leaf_weights,
            "parent_set_ratio": config.parent_set_ratio,
            "parent_mask_key": PARENT_MASK_KEY,
            "parent_set_active_key": PARENT_SET_ACTIVE_KEY,
            "protein_ratio": config.protein_ratio,
            "protein_point_loss": config.protein_point_loss,
            "protein_point_loss_ratio": config.protein_point_loss_ratio,
            "protein_distribution_loss_ratio": (
                config.protein_distribution_loss_ratio
            ),
            "protein_target_key": PROTEIN_TARGET_KEY,
            "protein_mask_key": PROTEIN_MASK_KEY,
            "protein_loss_weight_key": PROTEIN_LOSS_WEIGHT_KEY,
        },
    )

    latent = model.get_latent_representation().astype(np.float32)
    protein_prediction = np.zeros_like(protein_values)
    if protein_names:
        decoder = model.module.protein_decoder
        decoder.eval()
        decoder_device = next(decoder.parameters()).device
        with torch.no_grad():
            for start in range(0, len(latent), config.batch_size):
                stop = min(start + config.batch_size, len(latent))
                z = torch.from_numpy(latent[start:stop]).to(decoder_device)
                protein_prediction[start:stop] = decoder(z).cpu().numpy()
        data.obsm["protein_prediction"] = protein_prediction
        data.uns["protein_names"] = protein_names

    data.obsm["X_scanvi"] = latent
    data.uns["leaf_names"] = leaves
    data.uns["citepool_version"] = __version__
    if config.compute_umap:
        sc.pp.neighbors(data, use_rep="X_scanvi", n_neighbors=30, random_state=config.seed)
        sc.tl.umap(data, min_dist=0.25, random_state=config.seed)
        data.obsm["X_umap_scanvi"] = np.asarray(
            data.obsm["X_umap"], dtype=np.float32
        ).copy()
    if input_umap is not None:
        data.obsm["X_umap_input"] = input_umap

    data.uns["fixed_clusters"] = True
    data.obs["final_leaf"] = data.obs["fixed_cluster"].copy()
    data.obs[["batch", "final_leaf"]].to_csv(
        config.output_dir / "final_leaf_assignments.csv", index_label="cell_barcode"
    )

    if protein_names:
        variance = np.asarray(data.uns["protein_loss_variance"], dtype=float)
        manual_marker_weight = np.asarray(
            data.uns["protein_loss_manual_marker_weight"], dtype=float
        )
        pd.DataFrame({
            "protein": protein_names,
            "target_variance": variance,
            "inverse_variance_weight": (
                1.0 / variance
                if config.protein_variance_normalize
                else np.ones(len(protein_names))
            ),
            "manual_marker_weight": manual_marker_weight,
            "effective_marker_weight": manual_marker_weight * (
                1.0 / variance
                if config.protein_variance_normalize
                else np.ones(len(protein_names))
            ),
        }).to_csv(
            config.output_dir / "protein_loss_marker_weights.csv", index=False
        )
        celltype_weight_data = data.uns.get("protein_loss_celltype_weights", {})
        if celltype_weight_data:
            pd.DataFrame(celltype_weight_data).to_csv(
                config.output_dir / "protein_loss_celltype_weights.csv", index=False
            )
        torch.save(
            model.module.protein_decoder.state_dict(),
            config.output_dir / "protein_decoder.pt",
        )
        (config.output_dir / "protein_decoder_config.json").write_text(
            json.dumps({
                "architecture": (
                    "independent_heads"
                    if config.protein_independent_heads else "joint_head"
                ),
                "n_latent": config.n_latent,
                "hidden_dim": config.protein_hidden_dim,
                "n_proteins": len(protein_names),
                "protein_names": protein_names,
            }, indent=2) + "\n"
        )
        reconstructed = ad.AnnData(
            X=protein_prediction,
            obs=data.obs.copy(),
            var=pd.DataFrame(index=pd.Index(protein_names, name="protein")),
        )
        reconstructed.layers["target"] = protein_values
        reconstructed.layers["normalized_mask"] = protein_mask.astype(bool)
        reconstructed.uns["citepool_version"] = __version__
        reconstructed.write_h5ad(
            config.output_dir / "proteins.h5ad", compression="gzip"
        )
        delattr(model.module, "protein_decoder")
    model.save(config.output_dir / "scanvi_model", overwrite=True)
    data.write_h5ad(
        config.output_dir / "embedding.h5ad", compression="gzip"
    )
    summary = {
        "citepool_version": __version__,
        "scvi_tools_version": scvi.__version__,
        "modification": (
            "one descendant-set classifier likelihood for taxonomy and "
            "resolution-atlas internal-node cells"
        ),
        "resolution_atlas_parent_sets": bool(
            config.use_resolution_atlas_parent_sets
        ),
        "cluster_label_supervision_enabled": bool(config.use_label_supervision),
        "n_cells": int(data.n_obs),
        "n_batches": int(data.obs["batch"].nunique()),
        "n_terminal_leaves": len(leaves),
        "n_terminal_cells": int(terminal.sum()),
        "n_partial_parent_cells": int((assignment_level == "partial_parent").sum()),
        "n_resolution_atlas_parent_cells": int(
            data.obs["resolution_atlas_parent_supervision"].sum()
        ),
        "n_fully_unlabeled_cells": int((assignment_level == "fully_unlabeled").sum()),
        "classification_ratio": config.classification_ratio,
        "classification_leaf_weights": config.classification_leaf_weights,
        "gene_min_cells": config.gene_min_cells,
        "hvg_selection_method": config.hvg_selection_method,
        "parent_set_ratio": config.parent_set_ratio,
        "protein_ratio": config.protein_ratio,
        "protein_point_loss": config.protein_point_loss,
        "protein_point_loss_ratio": config.protein_point_loss_ratio,
        "protein_distribution_loss_ratio": config.protein_distribution_loss_ratio,
        "protein_variance_normalize": config.protein_variance_normalize,
        "protein_celltype_sqrt_balance": config.protein_celltype_sqrt_balance,
        "protein_marker_weights": config.protein_marker_weights,
        "protein_independent_heads": config.protein_independent_heads,
        "protein_hidden_dim": config.protein_hidden_dim,
        "n_protein_markers": len(protein_names),
        "protein_decoder_uses_batch": False,
        "protein_masked_mae": float(
            np.abs(protein_prediction - protein_values)[
                protein_mask.astype(bool)
            ].mean()
        ) if protein_names else None,
        "runtime_minutes": (time.perf_counter() - started) / 60,
    }
    if fixed_data is not None:
        summary.update(
            modification="fixed cluster supervision for embedding and protein reconstruction",
            fixed_clusters=True,
            n_protein_targets=int(protein_mask.sum()),
            n_rna_only_cells=int((~protein_mask.astype(bool).any(axis=1)).sum()),
        )
        pd.DataFrame([{
            key: summary[key] for key in (
                "n_cells", "n_terminal_leaves", "n_protein_targets",
                "n_rna_only_cells", "protein_masked_mae"
            )
        }]).to_csv(config.output_dir / "metrics.csv", index=False)
    (config.output_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    return summary
