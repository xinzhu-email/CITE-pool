"""Convert discrete protein configurations to positive, negative and unknown labels."""

from collections import defaultdict
import numpy as np
import pandas as pd


def _siblings(leaves, edges):
    """Contract unbranched ancestors after pruning to the supervised leaves."""
    root = "VIRTUAL_ROOT"
    if root in leaves or len(set(leaves)) != len(leaves):
        raise ValueError("Invalid leaf identifiers")
    parent = {}
    for source, target in edges:
        if target in parent and parent[target] != source:
            raise ValueError(f"Multiple parents for {target}")
        parent[target] = source
    children = defaultdict(set)
    for leaf in leaves:
        node = leaf
        visited = {node}
        while node in parent:
            ancestor = parent[node]
            if ancestor in visited or ancestor in leaves:
                raise ValueError(f"Cycle or nested active leaf at {ancestor}")
            children[ancestor].add(node)
            visited.add(ancestor)
            node = ancestor
        children[root].add(node)

    def branching_parent(leaf):
        node = parent.get(leaf, root)
        while node != root and len(children[node]) == 1:
            node = parent.get(node, root)
        return node

    direct = np.array([branching_parent(leaf) for leaf in leaves])
    return (direct[:, None] == direct[None, :]) & ~np.eye(len(direct), dtype=bool)


def _evidence(allowed, terminal, annotated, siblings):
    """Parent-only cells exclude all leaves outside their candidate set."""
    positive = terminal[:, None] & allowed
    negative = annotated[:, None] & ~allowed
    weights = (positive | negative).astype(np.float32)
    # Double the cost only when all possible identities are siblings of a negative head.
    compatible = allowed.astype(np.int32) @ siblings.astype(np.int32)
    near = negative & (compatible == allowed.sum(1, keepdims=True))
    weights[near] *= 2
    return positive.astype(np.float32), weights


def protein_targets(a, taxonomy_dir):
    """Read a taxonomy and align its constraints to RNA rows by cell barcode."""
    from ..identity._taxonomy import _apply_resolution_atlas_supervision, taxonomy_masks

    folder = taxonomy_dir / "tables"
    node, kind = "assigned_taxonomy_node_id", "assigned_node_kind"
    fields = {
        "cell_barcode",
        "batch",
        node,
        kind,
        "aligned_leaf_id",
        "atlas_node_id",
        "rna_assignment_level",
        "rna_refinement_parent_leaf",
    }
    cells = pd.read_csv(
        folder / "cell_taxonomy_assignments.csv",
        dtype=str,
        usecols=lambda k: k in fields,
        index_col="cell_barcode",
    )
    if not cells.index.is_unique or cells.index.hasnans:
        raise ValueError("The protein taxonomy requires unique cell barcodes")
    cells = cells.loc[~cells[kind].eq("unlabeled")].copy()
    if not cells.index.isin(a.obs_names).all():
        raise ValueError("A labelled protein barcode is absent from the RNA cells")
    if "batch" in cells and not np.array_equal(
        cells.batch, a.obs.loc[cells.index, "batch"].to_numpy(str)
    ):
        raise ValueError("Protein and RNA batches disagree for matched cells")
    cells, _ = _apply_resolution_atlas_supervision(
        taxonomy_dir, cells, node, kind, enabled=True
    )
    leaves, mask = taxonomy_masks(
        taxonomy_dir, cells, node, kind, use_resolution_atlas_parent_sets=True
    )
    leaves = list(map(str, leaves))
    if len(leaves) < 2:
        raise ValueError("Binary RNA heads require at least two supervised protein identities")
    allowed = np.ones((a.n_obs, len(leaves)), bool)
    loc = a.obs_names.get_indexer(cells.index)
    allowed[loc] = mask.astype(bool)
    terminal = np.zeros(a.n_obs, bool)
    terminal[loc] = cells[kind].eq("leaf").to_numpy()
    annotated = np.zeros(a.n_obs, bool)
    annotated[loc] = True
    tree = pd.read_csv(folder / "taxonomy_edges.csv", dtype=str)[["parent", "child"]]
    siblings = _siblings(leaves, tree.itertuples(index=False, name=None))
    y, w = _evidence(allowed, terminal, annotated, siblings)
    return leaves, allowed, y, w
