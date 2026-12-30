"""Discover recurring RNA splits, then retain branches confirmed in both directions."""

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
import scanpy as sc
import torch

from ..classifier import local_fit
from ._otsu import rotate
from ._split import child_eligibility, enough_support, initial_groups, propose, required_batches, route
from ._validation import node_hvgs, validate


def _features(data, genes, x, ix, local, mask, loading):
    hvg = data.var_names[mask].tolist()
    extras = np.flatnonzero(~np.isin(genes, hvg))
    features = np.empty((len(ix), local.shape[1] + len(extras)), dtype=np.float32)
    features[:, :local.shape[1]] = local
    features[:, local.shape[1]:] = x[np.ix_(ix, extras)]
    init = np.zeros((2, features.shape[1]), dtype=np.float32)
    init[1, :local.shape[1]] = loading
    init[0] = -init[1]
    return features, init, hvg, extras


def refine(a, roots, genes, x, output_dir, *, device="cpu", seed=2026):
    """Refine identities using PCA/GMM initialization and a soft Otsu projection.

    Parameters
    ----------
    a
        RNA-only AnnData with counts in X, unique barcodes and genes, and
        batch labels in obs['batch']. The input is left unchanged.
    roots
        Initial identity per cell in the same row order as a.
    genes, x
        Global classifier gene names and its transformed cell-by-gene matrix.
    output_dir
        Folder for predictions.csv.gz, nodes.csv, decisions.csv, folds.csv
        and the transfer checkpoints and RNA logits of retained splits.
    device, seed
        PyTorch device and random seed for each sibling fit.

    Returns
    -------
    pandas.DataFrame
        Columns id, batch, root and pred in input cell order. Each accepted
        split appends .0 or .1. A tree without accepted splits keeps its roots.
    """
    roots = np.asarray(roots)
    genes = np.asarray(genes, dtype=str)
    if not a.n_obs or roots.shape != (a.n_obs,) or pd.isna(roots).any():
        raise ValueError("Provide one nonmissing initial identity per RNA cell")
    if not a.obs_names.is_unique or not a.var_names.is_unique or not pd.Index(genes).is_unique:
        raise ValueError("RNA cell IDs and gene names must be unique")
    if x.shape != (a.n_obs, len(genes)) or not pd.Index(genes).isin(a.var_names).all():
        raise ValueError("Global RNA features must match the cells and supplied genes")
    if "batch" not in a.obs or a.obs["batch"].isna().any():
        raise ValueError("Provide a batch for every RNA cell")
    roots = roots.astype(str)
    for name in np.unique(roots):
        if not name or "/" in name or "\\" in name or name in {".", ".."}:
            raise ValueError("Root names must be nonempty filename components")
    out = Path(output_dir)
    out.mkdir(exist_ok=True, parents=True)
    ids = a.obs_names.to_numpy(str)
    batch = a.obs["batch"].to_numpy(str)
    data = ad.AnnData(
        X=sparse.csr_matrix(a.X, dtype=np.float32, copy=True),
        obs=a.obs[["batch"]].copy(),
        var=pd.DataFrame(index=a.var_names.copy()),
    )
    counts = data[:, genes].X.copy()
    sc.pp.normalize_total(data, target_sum=10000)
    sc.pp.log1p(data)
    need = required_batches(len(np.unique(batch)))
    pred = roots.astype(object)
    nodes, decisions, fold_rows = [], [], []

    def visit(ix, eligible, name, depth, ancestors_kept):
        if not len(ix):
            return
        b = batch[ix]
        groups = {}
        for label in np.unique(b):
            mask = (b == label) & eligible
            if mask.sum() >= 100:
                groups[label] = mask
        row = dict(node=name, depth=depth, n=len(ix), eligible=eligible.sum(),
                   batches=len(groups), required=need, axis="", support=0,
                   post_support=0, status="ineligible")
        if ancestors_kept:
            nodes.append(row)
        if depth >= 8 or len(groups) < need:
            return
        local = data[ix].copy()
        mask, row["hvg_singletons"] = node_hvgs(local)
        u = local[:, mask].X.toarray().astype("float64")
        del local
        proposal = propose(u, b, groups, need, seed)
        if proposal is None:
            row["status"] = "no_candidate"
            return
        local = (u - proposal.mean) / proposal.sd
        del u
        rotation = rotate(local, b, proposal.labels, proposal.loading)
        # Only batches that passed the PCA screen can supply supervision.
        supported = {k: m for k, m in groups.items() if (proposal.labels[m] >= 0).any()}
        y, support, _ = initial_groups(local @ rotation.direction, supported, seed)
        changed = (y >= 0) & (y != proposal.labels)
        row.update(proposed_axis=proposal.axis, pca_support=proposal.support, support=support,
                   info=proposal.score,
                   otsu_start=rotation.start, otsu_end=rotation.end, otsu_cosine=rotation.cosine,
                   otsu_reassigned=changed.sum())
        if not enough_support(y, support, need):
            row["status"] = "otsu_gmm_failed"
            return
        features, init, hvg, extras = _features(data, genes, x, ix, local, mask, rotation.direction)
        del local
        logits, model = local_fit(
            features, b, y, init, eligible=eligible, device=device, seed=seed, return_model=True
        )
        del features
        child, _, _, votes = route(logits, b, y, seed=seed)
        row.update(post_support=votes, low=(y == 0).sum(), high=(y == 1).sum())
        if votes < need:
            row["status"] = "post_failed"
            return

        recalls, rows = validate(data, ix, y, eligible, genes, counts, device=device, seed=seed)
        fold_rows.extend(dict(node=name, **r) for r in rows)
        action = "keep" if min(recalls) >= 0.8 else "collapse"
        if not ancestors_kept:
            action = "ancestor"
        decisions.append(dict(node=name, n0=row["low"], n1=row["high"],
                              recall0=recalls[0], recall1=recalls[1], action=action))
        keep = action == "keep"
        row.update(status="accepted" if keep else "pruned",
                   differences=((y >= 0) & (child != y)).sum(), n_pca=len(hvg),
                   n_features=init.shape[1])
        leaves = [name + ".0", name + ".1"]
        if keep:
            row["axis"] = proposal.axis
            pred[ix] = np.asarray(leaves)[child]
            np.savez_compressed(
                out / f"{name}.scores.npz", ids=ids[ix], leaves=leaves, logits=logits
            )
            checkpoint = dict(
                state=model.cpu().state_dict(), batches=np.unique(b).tolist(),
                genes=hvg + genes[extras].tolist(), leaves=leaves, hvg=hvg,
                extras=torch.from_numpy(extras), mu=torch.from_numpy(proposal.mean),
                sd=torch.from_numpy(proposal.sd),
                pca_loading=torch.from_numpy(proposal.loading.copy()),
                otsu_loading=torch.from_numpy(rotation.direction),
            )
            torch.save(checkpoint, out / (name + ".pt"))
        del model
        # Evaluate the full proposal tree for diagnostics, even when an ancestor
        # failed. Only retained branches may change the final labels.
        for k, leaf in enumerate(leaves):
            allowed = child_eligibility(logits, b, groups, eligible, k, seed)
            selected = child == k
            visit(ix[selected], allowed[selected], leaf, depth + 1, keep)

    for name in np.unique(roots):
        rows = np.flatnonzero(roots == name)
        visit(rows, np.ones(len(rows), dtype=bool), str(name), 0, True)

    pd.DataFrame(nodes).to_csv(out / "nodes.csv", index=False)
    pd.DataFrame(decisions, columns=["node", "n0", "n1", "recall0", "recall1", "action"]).to_csv(
        out / "decisions.csv", index=False
    )
    pd.DataFrame(fold_rows, columns=[
        "node", "fold", "side", "train", "test", "correct", "recall", "support"
    ]).to_csv(out / "folds.csv", index=False)
    result = pd.DataFrame(dict(id=ids, batch=batch, root=roots, pred=pred))
    result.to_csv(out / "predictions.csv.gz", index=False)
    return result
