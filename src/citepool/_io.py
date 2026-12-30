"""Count matrices and run artifacts shared by the public interfaces."""

from dataclasses import dataclass
from pathlib import Path
from typing import Union
import anndata as ad
import pandas as pd
import numpy as np
from scipy import sparse
from scipy.special import expit
import torch
from ._counts import _validate_counts

Data = Union[str, Path, ad.AnnData]


def read(data: Data):
    return data if isinstance(data, ad.AnnData) else ad.read_h5ad(data)


def device_name(device):
    if device not in ("auto", "cuda", "cpu"):
        raise ValueError(
            "Choose 'auto', 'cuda' or 'cpu'. Use CUDA_VISIBLE_DEVICES to select a GPU."
        )
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def destination(path):
    path = Path(path)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(
            f"Use an empty output directory. Existing files at {path} were preserved."
        )
    path.mkdir(parents=True, exist_ok=True)
    return path


def rna_counts(source: Data):
    data = read(source)
    if (
        "batch" not in data.obs
        or data.obs.batch.isna().any()
        or data.obs.batch.astype(str).str.strip().eq("").any()
    ):
        raise ValueError("Each RNA cell requires obs['batch']")
    feature = (
        data.var["feature_types"].eq("Gene Expression").to_numpy()
        if "feature_types" in data.var
        else np.ones(data.n_vars, bool)
    )
    if (
        not feature.any()
        or not data.var_names[feature].is_unique
        or not data.obs_names.is_unique
    ):
        raise ValueError("RNA counts must have unique gene and cell names")
    x = sparse.csr_matrix(data.X[:, feature], dtype=np.float32)
    _validate_counts(x, "RNA")
    var = pd.DataFrame({"feature_types": "Gene Expression"}, index=data.var_names[feature])
    return ad.AnnData(X=x, obs=data.obs[["batch"]].copy(), var=var)


@dataclass(frozen=True)
class IdentityRun:
    """Reopen an identity model with IdentityRun(path)."""

    path: Path

    def __post_init__(self):
        object.__setattr__(self, "path", Path(self.path))

    @property
    def labels(self):
        return pd.read_csv(
            self.path / "predictions.csv.gz", dtype=str, keep_default_na=False
        ).set_index("id")

    @property
    def root_pseudomarkers(self) -> pd.DataFrame:
        """Independent sigmoid scores from the first RNA heads, before local splits."""
        calls = self.labels
        with np.load(self.path / "root_scores.npz") as scores:
            z = scores["logits"].astype(np.float64)
            names = scores["leaves"]
            if "ids" in scores and not np.array_equal(scores["ids"], calls.index):
                raise ValueError("Root scores and cell IDs are out of order")
        if not np.isfinite(z).all() or not np.array_equal(names[z.argmax(1)], calls.root):
            raise ValueError("Root scores disagree with the assigned identities")
        return pd.DataFrame(expit(z), index=calls.index, columns=names)

    @property
    def markers(self):
        return pd.read_csv(
            self.path / "markers.csv", dtype=str, keep_default_na=False
        ).gene.tolist()


@dataclass(frozen=True)
class CITEpoolRun:
    """A fitted run. Matrices are loaded on demand in the original cell order."""

    path: Path

    def __post_init__(self):
        object.__setattr__(self, "path", Path(self.path))

    @property
    def labels(self):
        return (
            pd.read_csv(
                self.path / "representation/final_leaf_assignments.csv",
                dtype=str,
                keep_default_na=False,
            )
            .set_index("cell_barcode")
            .final_leaf
        )

    def read(self) -> ad.AnnData:
        """Return marker counts with obs.final_leaf, obsm.X_scanvi and obsm.protein_prediction."""
        return ad.read_h5ad(self.path / "representation/embedding.h5ad")

    def proteins(self) -> ad.AnnData:
        """Return predicted protein values with ordered names and the measured-target mask."""
        return ad.read_h5ad(self.path / "representation/proteins.h5ad")
