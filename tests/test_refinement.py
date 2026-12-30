"""Small CPU checks for the public RNA refinement and transfer contracts."""

from pathlib import Path
import tempfile
import unittest

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
import torch

from citepool.classifier import StagedIdentity, transform
from citepool.refinement import refine, route
from citepool.refinement._split import required_batches
from citepool.refinement._validation import folds


def _data(x):
    return ad.AnnData(
        sparse.csr_matrix(x, dtype=np.float32),
        obs=pd.DataFrame({"batch": "a"}, index=[f"c{i}" for i in range(len(x))]),
    )


class RefinementTest(unittest.TestCase):
    def test_batch_rule(self):
        self.assertEqual([required_batches(k) for k in (1, 2, 3, 4, 7)], [1, 1, 1, 2, 2])

    def test_fold_membership_stable_by_cell_id(self):
        names = np.array([f"cell_{i}" for i in range(161)])
        batch = np.array(["a", "b", "c"] * 53 + ["a", "a"])
        labels = np.repeat([0, 1, -1], [67, 73, 21])
        f = folds(names, batch, labels)
        rev = folds(names[::-1], batch[::-1], labels[::-1])
        np.testing.assert_array_equal(f, rev[::-1])
        for k in (0, 1, -1):
            self.assertLessEqual(np.ptp(np.bincount(f[labels == k], minlength=2)), 1)

    def test_query_assignment_uses_only_fit_rows(self):
        gap = np.r_[np.linspace(2, 3, 30), np.linspace(6, 7, 30), 3.1, 6.1]
        b = np.repeat("a", len(gap))
        training = np.arange(len(gap)) < 60
        z = np.column_stack((np.zeros_like(gap), gap))
        child, raw, p, votes = route(z, b, train=training)
        self.assertEqual(votes, 0)
        self.assertTrue(raw.all())
        self.assertEqual(child[-2:].tolist(), [0, 1])
        z[-2:, 1] = 100
        revised = route(z, b, train=training)[2]
        np.testing.assert_array_equal(p[:-2], revised[:-2])
        with self.assertRaises(ValueError):
            route(z, b, np.ones(len(b)), train=training)

    def test_no_split_keeps_root_and_writes_readable_tables(self):
        for n in (30, 150):
            with self.subTest(n=n), tempfile.TemporaryDirectory() as tmp:
                a = _data(np.ones((n, 520)))
                genes = a.var_names.to_numpy()
                labels = refine(a, np.repeat("root", n), genes, transform(a.X)[0], tmp)
                np.testing.assert_array_equal(labels.pred, labels.root)
                self.assertEqual(pd.read_csv(Path(tmp) / "nodes.csv").node.tolist(), ["root"])
                self.assertTrue(pd.read_csv(Path(tmp) / "decisions.csv").empty)
                self.assertTrue(pd.read_csv(Path(tmp) / "folds.csv").empty)
                self.assertFalse(list(Path(tmp).glob("*.pt")))

    def test_sibling_validation_and_checkpoint(self):
        x = 1 + np.random.default_rng(2).poisson(3, size=(240, 8))
        x[:120, :4] += 30
        x[120:, 4:] += 30
        a = _data(x)
        with tempfile.TemporaryDirectory() as tmp:
            genes = a.var_names.to_numpy()
            labels = refine(a, np.repeat("A", 240), genes, transform(a.X)[0], tmp)
            np.testing.assert_array_equal(a.X.toarray(), x)
            self.assertEqual(labels.pred.nunique(), 2)
            self.assertEqual(labels.pred[:120].nunique(), 1)
            decisions = pd.read_csv(Path(tmp) / "decisions.csv")
            self.assertEqual(decisions.action.tolist(), ["keep"])
            checks = pd.read_csv(Path(tmp) / "folds.csv")
            self.assertEqual(checks.groupby("side").test.sum().tolist(), [120, 120])
            self.assertTrue(checks.recall.ge(0.8).all())
            ck = torch.load(Path(tmp) / "A.pt", map_location="cpu", weights_only=True)
            self.assertEqual(ck["leaves"], ["A.0", "A.1"])
            self.assertEqual(ck["genes"], genes.tolist())
            row = pd.read_csv(Path(tmp) / "nodes.csv").iloc[0]
            self.assertLess(row.otsu_end, row.otsu_start)
            self.assertLess(row.otsu_cosine, 1.)
            self.assertAlmostEqual(ck["otsu_loading"].norm().item(), 1.)
            self.assertAlmostEqual(
                ck["pca_loading"].dot(ck["otsu_loading"]).item(), row.otsu_cosine
            )
            with np.load(Path(tmp) / "A.scores.npz") as scores:
                np.testing.assert_array_equal(scores["ids"], a.obs_names)
                np.testing.assert_array_equal(scores["leaves"], ck["leaves"])
                self.assertEqual(scores["logits"].shape, (len(a), 2))
            m = StagedIdentity(len(ck["genes"]), ck["state"]["support"])
            m.load_state_dict(ck["state"])


if __name__ == "__main__":
    unittest.main()
