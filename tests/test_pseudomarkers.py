"""Check global RNA scores and the comparison population of each local head."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import pearsonr

from citepool import IdentityRun
from experiments.section1 import figure_2e, figure_2f


class PseudoMarkerTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.tree = IdentityRun(work.name)
        self.ids = np.array(["c1", "c2", "c3", "c4", "c5", "c6"])
        names = np.array(list("abcdef"))
        self.z = np.eye(6) * 3 + 0.5
        self.z[1, 3] = 1.5
        np.savez(self.tree.path / "root_scores.npz", logits=self.z, leaves=names, ids=self.ids)
        pd.DataFrame(dict(id=self.ids, root=names, pred=np.char.add(names, ".1"))).to_csv(
            self.tree.path / "predictions.csv.gz", index=False
        )

    def test_independent_scores_and_barcode_validation(self):
        scores = self.tree.root_pseudomarkers
        np.testing.assert_allclose(scores, expit(self.z))
        self.assertTrue(scores.sum(axis=1).gt(1).all())
        self.tree.labels.iloc[::-1].to_csv(self.tree.path / "predictions.csv.gz")
        with self.assertRaisesRegex(ValueError, "cell IDs"):
            _ = self.tree.root_pseudomarkers

    def test_terminal_heads_use_immediate_parent_and_unsplit_roots_use_all_cells(self):
        root = np.array(list("aaaabb"))
        pred = ["a.0.0", "a.0.1", "a.1", "a.1", "b", "b"]
        pd.DataFrame(dict(id=self.ids, root=root, pred=pred)).to_csv(
            self.tree.path / "predictions.csv.gz", index=False
        )
        for parent, n, labels, z in [
            ("root", 6, ["a", "b"], [2, 3, 4, 5, -1, -2]),
            ("a", 4, ["a.0", "a.1"], [2, 3, -1, -2]),
            ("a.0", 2, ["a.0.0", "a.0.1"], [100, 90]),
        ]:
            file = "root_scores.npz" if parent == "root" else f"{parent}.scores.npz"
            np.savez(self.tree.path / file, logits=np.c_[z, np.negative(z)],
                     ids=self.ids[:n], leaves=labels)
        subtype = pd.Series(["CD4", "CD4", "CD4", "CD4", "B", "B"], index=self.ids)
        figure_2e(self.tree, subtype.iloc[::-1])
        table = pd.read_csv(self.tree.path / "figure_2e.csv", index_col="node")
        self.assertEqual(table.n_negative.to_dict(), {"a.0.0": 1, "a.0.1": 1, "a.1": 2, "b": 4})
        self.assertEqual(table.loc["a.0.0", "comparison_pool"], "a.0")
        self.assertEqual(table.loc["b", "cell_type"], "B")
        self.assertTrue(table.AUROC.eq(1).all())
        hist = pd.read_csv(self.tree.path / "figure_2e_histograms.csv")
        self.assertEqual(hist.groupby("node")["count"].sum().to_dict(),
                         {"a.0.0": 2, "a.0.1": 2, "a.1": 4, "b": 6})

    def test_held_out_antibodies_and_repeated_lineage(self):
        proteins = ["CD19", "CD4", "CD8", "CD56", "CD14", "CD20", "IgD"]
        measured = np.ones((6, 7), dtype=bool)
        measured[2, 2] = False
        measured[:3, -1] = False
        counts = np.arange(48).reshape(6, 8)
        counts[3, 3] = 120  # measured CD8 in the other CD8-positive cell
        counts[:, 1:][~measured] = 9999
        data = ad.AnnData(
            counts,
            obs=pd.DataFrame(
                dict(
                    batch=["one"] * 6,
                    subtype=["B.MEM", "CD4.T", "CD8.T", "CD8.T", "NK.1", "cMono"],
                ),
                index=self.ids,
            ),
            var=pd.DataFrame(
                {"feature_types": ["Gene Expression"] + ["Antibody Capture"] * 7},
                index=["CD8", *proteins],
            ),
            obsm={"protein_measurement_mask": measured},
        )
        with patch("experiments.section1.ad.read_h5ad", return_value=data), patch(
            "experiments.section1.cp.fit_identity", return_value=self.tree
        ) as fit:
            figure_2f(Path("input.h5ad"), self.tree.path)
        training = fit.call_args.args[0]
        self.assertEqual(training.var_names.tolist(), ["CD8", "CD20", "IgD"])
        np.testing.assert_array_equal(training.obsm["protein_measurement_mask"], measured[:, 5:])
        np.testing.assert_array_equal(training.X[:, 0], counts[:, 0])
        self.assertEqual(training.obs.columns.tolist(), ["batch"])
        scores = pd.read_csv(self.tree.path / "pseudo_markers.csv.gz", index_col="id")
        self.assertEqual(scores.columns.tolist(), proteins[:5])
        np.testing.assert_allclose(scores.CD8, expit(self.z[:, 2:4].max(1)))
        self.assertTrue(scores.le(1).all().all())

        metrics = pd.read_csv(self.tree.path / "figure_2f.csv", index_col="marker")
        log_counts = np.where(measured, np.log1p(counts[:, 1:].astype(np.float32)), np.nan)
        cd8 = log_counts[:, 2] - np.nanmean(log_counts, axis=1)
        use = measured[:, 2]
        expected = pearsonr(cd8[use], scores.CD8[use]).statistic
        self.assertAlmostEqual(metrics.loc["CD8", "pearson"], expected, places=5)

    def test_full_panel_requires_measurement_mask(self):
        data = ad.AnnData(
            np.ones((1, 1)),
            var=pd.DataFrame({"feature_types": ["Antibody Capture"]}, index=["CD19"]),
        )
        with patch("experiments.section1.ad.read_h5ad", return_value=data):
            with self.assertRaisesRegex(ValueError, "protein_measurement_mask"):
                figure_2f(Path("input.h5ad"), self.tree.path)
