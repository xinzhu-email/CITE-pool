"""Select a cross-batch PCA direction and test sibling score distributions."""

from dataclasses import dataclass
from statistics import NormalDist

import diptest
import numpy as np
from scipy.special import entr
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture


@dataclass(frozen=True)
class _Criteria:
    separation: float
    bic: float
    dip: float = 0.004
    entropy: float = 0.20


_INITIAL = _Criteria(separation=0.50, bic=0.05)
_FINAL = _Criteria(separation=0.60, bic=0.10)


@dataclass
class Proposal:
    axis: str
    labels: np.ndarray
    loading: np.ndarray
    mean: np.ndarray
    sd: np.ndarray
    support: int
    score: float


def required_batches(total):
    """Count all batches in the experiment, including those absent at this node."""
    return 2 if total > 3 else 1


def scale(x):
    sd = x.std(0, ddof=1)
    return np.where(sd > 1e-8, sd, 1.0)


def _entropy(p):
    return entr(p).sum(axis=-1) / np.log(2)


def _mixture(z, seed, components=2):
    return GaussianMixture(n_components=components, random_state=seed).fit(z[:, None])


def _evaluate(z, criteria, seed):
    """Label the higher-mean component as 1, and evaluate one vs two Gaussians."""
    pair = _mixture(z, seed)
    left, right = pair.covariances_.ravel()
    distance = np.ptp(pair.means_) ** 2 / (4 * (left + right))
    distance += 0.5 * np.log((left + right) / (2 * np.sqrt(left * right)))
    separation = -np.expm1(-distance)
    bic = (_mixture(z, seed, 1).bic(z[:, None]) - pair.bic(z[:, None])) / len(z)
    probabilities = pair.predict_proba(z[:, None])
    high = pair.means_.argmax()
    labels = (probabilities.argmax(1) == high).astype(int)
    passed = bool(
        pair.converged_
        and np.ptp(pair.means_) > 0
        and np.ptp(labels)
        and separation >= criteria.separation
        and bic >= criteria.bic
        and diptest.dipstat(z) >= criteria.dip
        and _entropy(pair.weights_) >= criteria.entropy
    )
    information = _entropy(probabilities.mean(0)) - _entropy(probabilities).mean()
    return pair, labels, passed, information


def initial_groups(scores, groups, seed):
    """Fit per-batch GMMs on the supplied projection, leaving failed rows unlabelled."""
    labels = np.full(len(scores), -1)
    info, support = 0.0, 0
    for mask in groups.values():
        z = scores[mask]
        if np.ptp(z) == 0:
            continue
        _, y, passed, information = _evaluate(z, _INITIAL, seed)
        if passed:
            labels[mask] = y
            support += 1
            info += information
    return labels, support, info / len(groups)


def enough_support(labels, support, required):
    return support >= required and min((labels == 0).sum(), (labels == 1).sum()) >= 50


def propose(u, batch, groups, required, seed):
    """Rank candidate axes by mean variance, then by GMM assignment information."""
    directions, params = [], []
    for source in groups:
        rows = batch == source
        mu, sd = u[rows].mean(0), scale(u[rows])
        z = (u - mu) / sd
        if not z[rows].any():
            continue
        # ARPACK requires the requested rank to be less than both dimensions.
        rank = min(3, u.shape[1] - 1)
        if rank < 1:
            return None
        pc = PCA(rank, svd_solver="arpack", random_state=seed).fit(z[rows])
        directions.extend((z @ pc.components_.T).T)
        for k, loading in enumerate(pc.components_, start=1):
            params.append((f"{source}.PC{k}", loading, mu, sd))
    if not directions:
        return None

    scores = np.array(directions)
    variance = np.mean([scores[:, mask].var(1) for mask in groups.values()], axis=0)
    choices = []
    for j in np.argsort(-variance, kind="stable")[:3]:
        axis, loading, mu, sd = params[j]
        labels, support, info = initial_groups(scores[j], groups, seed)
        if enough_support(labels, support, required):
            choices.append(Proposal(axis, labels, loading, mu, sd, support, info))
    return max(choices, key=lambda s: (s.score, s.support), default=None)


def route(logits, batch, labels=None, *, train=None, seed=2026):
    """Route by the logit difference within each batch.

    Fit mixtures on the training rows only. Batches without supervision can
    receive labels but cannot vote for a split. Return the assigned child,
    raw argmax, high-component posterior and number of supporting batches.
    """
    logits = np.asarray(logits)
    batch = np.asarray(batch)
    n = len(batch)
    labels = np.full(n, -1) if labels is None else np.asarray(labels)
    train = np.ones(n, bool) if train is None else np.asarray(train, dtype=bool)
    if logits.shape != (n, 2) or labels.shape != (n,) or train.shape != (n,):
        raise ValueError("Expected two scores and one batch, label and train flag per cell")
    if (labels[~train] != -1).any():
        raise ValueError("Holdout labels must be masked with -1")
    score = logits[:, 1].astype(float) - logits[:, 0].astype(float)
    original = logits.argmax(1)
    child = original.copy()
    posterior = np.full(n, np.nan)
    votes = 0
    for name in np.unique(batch):
        mask = batch == name
        fit_rows = mask & train
        z = score[fit_rows]
        if len(z) < 2 or np.ptp(z) == 0:
            continue
        if (labels[fit_rows] >= 0).any():
            model, _, passed, _ = _evaluate(z, _FINAL, seed)
            votes += int(passed)
        else:
            model = _mixture(z, seed)
        if model.converged_ and np.ptp(model.means_) > 0:
            high = model.means_.argmax()
            prob = model.predict_proba(score[mask, None])
            posterior[mask] = prob[:, high]
            child[mask] = (prob.argmax(1) == high).astype(int)
    return child, original, posterior, votes


def child_eligibility(logits, batch, groups, eligible, branch, seed):
    """Apply the confidence and overlap checks before proposing deeper splits."""
    confident = eligible & (logits.max(1) >= np.log(9)) & (np.ptp(logits, axis=1) >= np.log(3))
    allowed = np.zeros(len(batch), bool)
    for name in groups:
        mask = batch == name
        z = logits[mask, branch].astype(float)
        if np.ptp(z) == 0:
            continue
        fit = _mixture(z, seed)
        a, b = [
            NormalDist(float(mu), np.sqrt(float(var)))
            for mu, var in zip(fit.means_.ravel(), fit.covariances_.ravel())
        ]
        allowed[mask] = fit.converged_ and a.overlap(b) <= 0.5
    return allowed & confident
