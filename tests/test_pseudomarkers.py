"""Figure 2f uses independent global RNA scores across cells."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
from scipy.special import expit

from citepool import IdentityRun
from experiments.section1 import figure_2f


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

    def test_held_out_antibodies_and_repeated_lineage(self):
        proteins = ["CD19", "CD4", "CD8", "CD56", "CD14", "CD20"]
        data = ad.AnnData(
            np.arange(42).reshape(6, 7),
            obs=pd.DataFrame(
                dict(
                    batch=["one"] * 6,
                    subtype=["B.MEM", "CD4.T", "CD8.T", "CD8.T", "NK.1", "cMono"],
                ),
                index=self.ids,
            ),
            var=pd.DataFrame(
                {"feature_types": ["Gene Expression"] + ["Antibody Capture"] * 6},
                index=["CD8", *proteins],
            ),
        )
        with patch("experiments.section1.ad.read_h5ad", return_value=data), patch(
            "experiments.section1.cp.fit_identity", return_value=self.tree
        ) as fit:
            figure_2f(Path("input.h5ad"), self.tree.path)
        training = fit.call_args.args[0]
        self.assertEqual(training.var_names.tolist(), ["CD8", "CD20"])
        self.assertEqual(training.obs.columns.tolist(), ["batch"])
        scores = pd.read_csv(self.tree.path / "pseudo_markers.csv.gz", index_col="id")
        self.assertEqual(scores.columns.tolist(), proteins[:5])
        np.testing.assert_allclose(scores.CD8, expit(self.z[:, 2:4].max(1)))
        self.assertTrue(scores.le(1).all().all())
