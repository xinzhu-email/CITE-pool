"""Small CPU checks for protein constraints, batch offsets and RNA training."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy import sparse

from citepool.classifier import StagedIdentity, fit_root, local_fit, transform
from citepool.classifier._targets import protein_targets


class ClassifierTests(unittest.TestCase):
    def test_normalization_from_training_counts(self):
        counts = sparse.csr_matrix([[0, 3], [0, 0], [3, 1]], dtype=np.float32)
        x, mu, sd = transform(counts)
        test, _, _ = transform(counts[1:].toarray(), mean=mu, std=sd)
        np.testing.assert_array_equal(test, x[1:])
        self.assertTrue(np.isfinite(test).all())

    def test_batch_corrections_and_unseen_batch(self):
        m = StagedIdentity(2, np.array([[True, True], [True, False]]))
        m.unfreeze()
        with torch.no_grad():
            m.delta_b.copy_(torch.tensor([[1.0, 2.0], [5.0, 6.0]]))
        m.eval()
        scores = m(torch.zeros((3, 2)), torch.tensor([0, 1, -1]))
        torch.testing.assert_close(scores, torch.tensor([[1.0, 2.0], [5.0, 2.0], [3.0, 2.0]]))

    def test_fit_without_labels_for_all_cells(self):
        a = ad.AnnData(
            sparse.csr_matrix(np.eye(5, dtype=np.float32)),
            obs=pd.DataFrame({"batch": ["ref"] * 5}, index=list("abcde")),
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            tables = path / "tables"
            tables.mkdir()
            (tables / "taxonomy_edges.csv").write_text("parent,child\nP,A\nP,B\n")
            (tables / "cell_taxonomy_assignments.csv").write_text(
                "cell_barcode,assigned_taxonomy_node_id,assigned_node_kind\n"
                "b,B,leaf\na,A,leaf\nc,C,leaf\nd,P,internal\nq,,unlabeled\n"
            )
            leaves, allowed, labels, w = protein_targets(a, path)
            self.assertEqual(leaves, ["A", "B", "C"])
            np.testing.assert_array_equal(allowed[3:], [[1, 1, 0], [1, 1, 1]])
            np.testing.assert_array_equal(labels[3:], np.zeros((2, 3)))
            np.testing.assert_array_equal(w[0], [1, 2, 1])
            np.testing.assert_array_equal(w[3:], [[0, 0, 1], [0, 0, 0]])
            roots, logits, x, ck = fit_root(a, path, genes=a.var_names)
            m = StagedIdentity(len(ck["genes"]), ck["state"]["support"])
            m.load_state_dict(ck["state"])
            replay = m.eval()(torch.from_numpy(x), torch.zeros(5, dtype=torch.long))
            np.testing.assert_allclose(logits, replay.detach().numpy(), atol=1e-6)
            np.testing.assert_array_equal(roots, np.asarray(leaves)[logits.argmax(1)])

    def test_local_fit_ignores_held_out_supervision(self):
        x = np.random.default_rng(3).normal(size=(12, 6)).astype("float32")
        batch = np.repeat(["one", "two"], 6)
        lab = np.tile([0, 1], 6)
        eligible = np.arange(len(lab)) < 10
        init = np.zeros((2, 6), np.float32)
        logits, _ = local_fit(x, batch, lab, init, eligible, return_model=True)
        lab[~eligible] = 1 - lab[~eligible]
        alternative = local_fit(x, batch, lab, init, eligible)
        np.testing.assert_array_equal(logits, alternative)
