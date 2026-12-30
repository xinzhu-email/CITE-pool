import numpy as np
from scipy import sparse


def _validate_counts(matrix, name):
    values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{name} must contain finite, nonnegative raw counts")
    if not np.allclose(values, np.rint(values), atol=1e-5, rtol=0):
        raise ValueError(f"{name} must contain raw counts, not normalized expression")


def dense(matrix):
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)
