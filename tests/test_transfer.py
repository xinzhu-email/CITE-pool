"""Check query isolation and pair corrections on small synthetic count matrices."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import anndata as ad
import numpy as np
import pandas as pd
import torch

import citepool as cp


class TransferTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.model = cp.IdentityRun(self.path)
        (self.path / "decisions.csv").write_text("node,action\n")
        state = {"linear.weight": torch.eye(2), "linear.bias": torch.zeros(2)}
        torch.save(
            dict(
                genes=["X", "Y"],
                leaves=["A", "B"],
                state=state,
                mean=torch.zeros(2),
                std=torch.ones(2),
            ),
            self.path / "root.pt",
        )
        self.query = ad.AnnData(
            np.array([[1, 6], [1, 5], [8, 1], [9, 1]], dtype=np.float32),
            obs=pd.DataFrame({"batch": ["test"] * 4}, index=["001", "002", "003", "004"]),
            var=pd.DataFrame(index=["Y", "X"]),
        )

    def test_query_uses_named_genes_and_no_truth(self):
        pair = ("A", "B")
        calls = cp.transfer(self.model, self.query, self.path / "one", pair=pair)
        self.assertEqual(calls.pred.tolist(), ["A", "A", "B", "B"])
        self.query.obs["subtype"] = ["B", "B", "A", "A"]
        other = cp.transfer(self.model, self.query, self.path / "two", pair=pair)
        pd.testing.assert_frame_equal(calls, other)
        delta = torch.load(self.path / "two/corrections.pt", weights_only=True)["root"]
        self.assertGreater(delta["deltaW"].abs().sum().item(), 0)
        for correction in delta.values():
            torch.testing.assert_close(correction[0], -correction[1])

    def test_constant_gap_leaves_shared_scores_unchanged(self):
        self.query.X[:] = [2, 6]
        calls = cp.transfer(self.model, self.query, self.path / "q", pair=("A", "B"))
        self.assertTrue(calls.pred.eq("A").all())
        diagnostics = pd.read_csv(self.path / "q/adaptation.csv")
        self.assertEqual(diagnostics.status.item(), "unchanged")

    def test_prevent_mixed_batches_and_overwriting(self):
        self.query.obs["batch"] = ["a", "b", "a", "b"]
        with self.assertRaises(ValueError):
            cp.transfer(self.model, self.query, self.path / "bad")
        with self.assertRaises(FileExistsError):
            cp.transfer(self.model, self.query[:1], self.path)
