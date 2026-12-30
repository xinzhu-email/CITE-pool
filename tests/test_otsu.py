"""Numerical and population checks for RNA projection learning."""

import unittest

import numpy as np
import torch

from citepool.refinement._otsu import _loss, _standardize, rotate


class OtsuTests(unittest.TestCase):
    def test_loss_and_gradients(self):
        batch = torch.tensor([0, 0, 0, 1, 1, 1, 1])
        sizes = torch.tensor([3.0, 4.0], dtype=torch.double)
        x = torch.tensor([-3., 0., 2., 11., 12., 13., 17.], dtype=torch.double)
        t = torch.tensor([-0.1, 0.3], dtype=torch.double)

        def objective(values, thresholds):
            return _loss(_standardize(values, batch, sizes), batch, sizes, thresholds)

        # Independent calculation from the two within-batch soft partitions.
        losses = []
        for k in (0, 1):
            raw = x[batch == k].numpy()
            z = (raw - raw.mean()) / raw.std()
            p = 1 / (1 + np.exp(-5 * (z - t[k].item())))
            gap = np.average(z, weights=p) - np.average(z, weights=1 - p)
            losses.append(1 - p.mean() * (1 - p.mean()) * gap**2)
        self.assertAlmostEqual(objective(x, t).item(), np.mean(losses), places=10)
        self.assertTrue(torch.autograd.gradcheck(objective, (x.requires_grad_(), t.requires_grad_())))

    def test_learned_direction_and_unsupported_rows(self):
        rng = np.random.default_rng(21)
        y = np.tile([0, 1], 150)
        batch = np.repeat(["a", "b"], [200, 100])
        x = rng.normal(size=(len(y), 3))
        x[:, 0] += 1.3 * (2 * y - 1)
        x[:, 1] += 3 * (2 * y - 1)
        w = np.array([1., 0., 0.])
        fit = rotate(x, batch, y, w)
        self.assertLess(fit.end, fit.start)
        self.assertAlmostEqual(np.linalg.norm(fit.direction), 1.0)
        self.assertGreater(fit.direction[1], 0.01)
        self.assertGreater(fit.cosine, 0)
        self.assertLess(fit.cosine, 1)

        # Offsets, per-batch rescaling and excluded cells leave the fit unchanged.
        x[batch == "b"] = x[batch == "b"] * 7 + 13
        test = rotate(
            np.vstack([x, [1e6, -1e6, 1e6]]), np.append(batch, "c"), np.append(y, -1), w
        )
        np.testing.assert_allclose(test.direction, fit.direction, atol=1e-10)
        self.assertAlmostEqual(test.end, fit.end, places=10)

    def test_two_sided_support_required(self):
        with self.assertRaisesRegex(ValueError, "two initial GMM groups"):
            rotate(np.eye(3), np.array(["a", "a", "b"]), np.array([0, 1, 1]), np.ones(3))
