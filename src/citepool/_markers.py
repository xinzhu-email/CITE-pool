"""Screen first-round marker genes with their expression in the training cells."""

import numpy as np
import pandas as pd
from scipy import sparse
from .classifier import StagedIdentity


def effective_weights(checkpoint):
    model = StagedIdentity(len(checkpoint["genes"]), checkpoint["state"]["support"])
    model.load_state_dict(checkpoint["state"])
    model.eval().requires_grad_(False)
    dw, _ = model.effective_deltas()
    return (model.linear.weight[None] + dw).numpy().mean(0)


def marker_table(genes, nodes, counts, total, root_calls, mean_weights):
    """Reproduce all_markers with any number of reference batches.

    Counts are unnormalized, ordered like genes. Library totals are for the full
    RNA panel. Mean weights are the arithmetic average of W + effective_delta_W.
    Annotation, query cells and query protein counts are not arguments.
    """
    genes, nodes = pd.Index(genes), pd.Index(nodes)
    y = nodes.get_indexer(root_calls)
    x = sparse.csr_matrix(counts, dtype=np.float32)
    total = np.asarray(total).reshape(-1)
    assert x.shape == (len(y), len(genes)) and len(total) == len(y) and (y >= 0).all()
    assert (
        genes.is_unique and nodes.is_unique and mean_weights.shape == (len(nodes), len(genes))
    )
    normalized = sparse.diags(10000 / np.maximum(1, total)) @ x
    normalized.data = np.log1p(normalized.data)
    active = np.unique(y)
    groups = active[:, None] == y[None, :]
    M = sparse.csr_matrix(groups / groups.sum(1, keepdims=True))
    means = (M @ normalized).toarray()
    detection = (M @ (x > 0)).toarray().clip(0.0, 1.0)
    z = (means - means.mean(0)) / np.maximum(1e-10, means.std(0))
    frames = []
    for j, i in enumerate(active):
        floor = np.median(means[j, means[j] > 0])
        frame = pd.DataFrame(
            dict(
                gene=genes,
                node=nodes[i],
                effective_mean=mean_weights[i],
                detection=detection[j],
                log_expression=means[j],
                expression_z=z[j],
                floor=floor,
            )
        )
        frame["selected"] = (
            (frame.effective_mean > 0)
            & (frame.detection >= 0.25)
            & (frame.expression_z >= 0.75)
            & (frame.log_expression >= floor)
        )
        frame["panel_rank"] = frame.loc[frame.selected, "effective_mean"].rank(
            ascending=False, method="first"
        )
        frames.append(frame)
    table = pd.concat(frames, ignore_index=True)
    selected = genes[genes.isin(table.loc[table.selected, "gene"])]
    if len(selected) == 0:
        raise ValueError("No expressed identity markers passed screening")
    return selected, table
