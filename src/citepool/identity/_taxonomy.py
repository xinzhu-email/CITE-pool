"""Protein tree constraints for the reference identity heads."""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd


def taxonomy_masks(
    table_dir: Path,
    cells: pd.DataFrame,
    supervision_node_key: str,
    supervision_kind_key: str,
    *,
    use_resolution_atlas_parent_sets: bool = True,
) -> tuple[list[str], np.ndarray]:
    """Build masks from training supervision, never from the audit tree.

    ``integrated_hierarchy_edges.csv`` is a structural union of taxonomy
    merges and resolution-atlas relations. It is useful for auditing, but
    its edges must not define classifier labels or descendant masks.
    Taxonomy descendants come only from ``taxonomy_edges``. Resolution-atlas
    parents are handled separately by projecting each atlas child to the
    active training label(s) observed for that child.
    """

    edges = pd.read_csv(table_dir / "tables/taxonomy_edges.csv", dtype=str)[
        ["parent", "child"]
    ].drop_duplicates(["parent", "child"])
    children: dict[str, list[str]] = {}
    for row in edges.itertuples(index=False):
        children.setdefault(str(row.parent), []).append(str(row.child))
    terminal = cells[supervision_kind_key].astype(str).eq("leaf")
    leaves = sorted(cells.loc[terminal, supervision_node_key].dropna().astype(str).unique())
    leaf_set = set(leaves)
    memo: dict[str, set[str]] = {}

    def descendants(node: str) -> set[str]:
        if node in memo:
            return memo[node]
        # A taxonomy-merge node is already in the classifier label universe;
        # stop there even if another audit graph contains descendants.
        if node in leaf_set:
            memo[node] = {node}
            return memo[node]

        answer = set()
        for child in children.get(node, []):
            answer.update(descendants(child))
        memo[node] = answer
        return answer

    atlas_parent_sets: dict[str, set[str]] = {}
    atlas_path = table_dir / "tables/resolution_atlas_edges.csv"
    training_label_key = (
        "assigned_taxonomy_node_id"
        if "assigned_taxonomy_node_id" in cells
        else supervision_node_key
    )
    if use_resolution_atlas_parent_sets and atlas_path.exists() and "aligned_leaf_id" in cells:
        atlas_edges = pd.read_csv(atlas_path, dtype=str)
        if {"parent", "child"}.issubset(atlas_edges.columns):
            aligned = cells["aligned_leaf_id"].astype(str)
            labels = cells[training_label_key]
            for row in atlas_edges[["parent", "child"]].itertuples(index=False):
                # RNA refinement can turn a former classifier leaf into an
                # internal taxonomy node.  Project every label observed for
                # the atlas child through the *current* taxonomy before
                # intersecting with the active classifier leaves.  A direct
                # ``& leaf_set`` silently discarded such internal labels and
                # allowed a single off-type terminal cell to become the
                # parent's only permitted class.
                child_labels: set[str] = set()
                observed = labels.loc[aligned.eq(str(row.child))].dropna()
                for value in observed.astype(str).unique():
                    if value in leaf_set:
                        child_labels.add(value)
                    else:
                        child_labels.update(descendants(value))
                atlas_parent_sets.setdefault(str(row.parent), set()).update(child_labels)

    mask = np.ones((len(cells), len(leaves)), dtype=np.float32)
    supervision_kind = cells[supervision_kind_key].astype(str).to_numpy()
    for index, value in enumerate(cells[supervision_node_key]):
        # Cells explicitly marked unlabeled may still retain their original
        # node for protein-target translation/audit, but must not receive a
        # descendant-set constraint in SCANVI.  Keeping the all-ones row
        # makes the parent-set likelihood neutral for these observations.
        if supervision_kind[index] == "unlabeled":
            continue
        if pd.isna(value) or str(value) in {"", "nan", "None", "__ROOT__"}:
            continue
        node = str(value)
        allowed = (
            atlas_parent_sets.get(node, set())
            if node in atlas_parent_sets
            else descendants(node)
        )
        if not allowed:
            # If all active labels under an atlas parent were filtered, keep
            # the neutral mask and skip the parent-set loss rather than
            # inventing a classifier class.
            if node in atlas_parent_sets:
                continue
            raise ValueError(f"supervision node {value!r} has no training descendants")
        observed_allowed = [leaf in allowed for leaf in leaves]
        # A parent may contain only aligned leaves that have no direct cells
        # in the classifier label universe (because those cells were assigned
        # to a broader final TAXON node).  In that case there is no valid
        # descendant class to constrain against; keep the neutral all-ones
        # mask rather than creating an impossible all-zero likelihood.
        if any(observed_allowed):
            mask[index] = observed_allowed
    validate_taxonomy_masks(
        cells,
        leaves,
        mask,
        supervision_node_key,
        supervision_kind_key,
    )
    return leaves, mask


def validate_taxonomy_masks(
    cells: pd.DataFrame,
    leaves: list[str],
    mask: np.ndarray,
    supervision_node_key: str,
    supervision_kind_key: str,
) -> None:
    """Validate the training-semantic leaf and parent mask contract."""

    if len(leaves) != len(set(leaves)):
        raise ValueError("classifier leaf labels are duplicated")
    if mask.shape != (len(cells), len(leaves)):
        raise ValueError(
            "parent mask shape does not match cells and classifier leaves: "
            f"{mask.shape} != {(len(cells), len(leaves))}"
        )
    if np.any(mask.sum(axis=1) == 0):
        raise ValueError("at least one supervision row has an empty allowed set")

    leaf_to_index = {leaf: index for index, leaf in enumerate(leaves)}
    kinds = cells[supervision_kind_key].astype(str).to_numpy()
    nodes = cells[supervision_node_key].astype(str).to_numpy()
    for index, (kind, node) in enumerate(zip(kinds, nodes)):
        if kind != "leaf":
            continue
        if node not in leaf_to_index:
            raise ValueError(f"training leaf {node!r} is absent from classifier leaves")
        expected = np.zeros(len(leaves), dtype=bool)
        expected[leaf_to_index[node]] = True
        if not np.array_equal(mask[index].astype(bool), expected):
            raise ValueError(f"training leaf {node!r} does not have an exact one-hot mask")


def _apply_resolution_atlas_supervision(
    table_dir: Path,
    cells: pd.DataFrame,
    supervision_node_key: str,
    supervision_kind_key: str,
    *,
    enabled: bool,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Promote atlas-parent cells without consulting the integrated tree.

    The integrated hierarchy is an audit-only union of several relation
    types. Training uses the final taxonomy label as its leaf label and uses
    only the explicit resolution-atlas parent IDs for parent supervision.
    """

    result = cells.copy()
    promoted = np.zeros(len(result), dtype=bool)
    if not enabled:
        result["resolution_atlas_parent_supervision"] = promoted
        return result, promoted

    atlas_path = table_dir / "tables/resolution_atlas_edges.csv"
    if not atlas_path.exists() or "atlas_node_id" not in result.columns:
        result["resolution_atlas_parent_supervision"] = promoted
        return result, promoted
    atlas_edges = pd.read_csv(atlas_path, dtype=str)
    if not {"parent", "child"}.issubset(atlas_edges.columns):
        result["resolution_atlas_parent_supervision"] = promoted
        return result, promoted
    parent_nodes = set(atlas_edges["parent"].dropna().astype(str))
    atlas_nodes = result["atlas_node_id"].astype(str)
    promoted_series = atlas_nodes.isin(parent_nodes)
    # A post-SCANVI RNA refinement is more specific than the older
    # resolution-atlas parent assignment.  Preserve cells that were
    # explicitly resolved from a refinement parent into a new terminal leaf;
    # otherwise the atlas promotion erases their labels before stage-two
    # training and leaves the new classifier head effectively unsupervised.
    if {
        "rna_assignment_level",
        "rna_refinement_parent_leaf",
        "assigned_taxonomy_node_id",
    }.issubset(result.columns):
        assigned = result["assigned_taxonomy_node_id"].astype(str)
        refinement_parent = result["rna_refinement_parent_leaf"].astype(str)
        refined_terminal = result["rna_assignment_level"].astype(str).eq(
            "terminal_leaf"
        ) & assigned.ne(refinement_parent)
        promoted_series &= ~refined_terminal
    promoted = promoted_series.to_numpy()
    if promoted.any():
        result.loc[promoted, supervision_node_key] = atlas_nodes.loc[promoted]
        result.loc[promoted, supervision_kind_key] = "internal"
    result["resolution_atlas_parent_supervision"] = promoted
    return result, promoted
