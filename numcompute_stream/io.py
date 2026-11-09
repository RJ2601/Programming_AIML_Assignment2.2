"""CSV loading and chunk iteration for simulated data streams.

Loading reuses the NumCompute CSV readers (``numcompute.io``), which wrap
``np.genfromtxt`` and turn empty cells into NaN. This module adds two
streaming helpers:

* :func:`load_xy` loads named feature columns and a label column from a CSV.
* :func:`iter_chunks` splits arrays into consecutive chunks, simulating data
  that arrives over time (no shuffling, so the original order is kept).
"""

import numpy as np

from numcompute.io import load_csv, load_csv_chunks, read_header
from numcompute.utils import check_array, check_same_length

__all__ = ["load_csv", "load_csv_chunks", "read_header", "load_xy", "iter_chunks"]


def load_xy(path, feature_columns, target_column, delimiter=","):
    """Load feature columns and a label column from a CSV file with a header.

    Parameters
    ----------
    path : str or path-like
        CSV file whose first line holds the column names.
    feature_columns : sequence of str
        Numeric columns to use as features. Empty cells become NaN.
    target_column : str
        Column holding the labels; read as strings.
    delimiter : str, default ","

    Returns
    -------
    X : ndarray of float64, shape (n_samples, n_features)
    y : ndarray of str, shape (n_samples,)

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If a requested column is not in the header, or no features are given.

    Complexity
    ----------
    O(n * d) time and memory for n rows and d columns.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> path = Path(tempfile.mkdtemp()) / "t.csv"
    >>> _ = path.write_text("a,b,label\\n1,2,yes\\n3,,no\\n")
    >>> X, y = load_xy(path, ["a", "b"], "label")
    >>> X
    array([[ 1.,  2.],
           [ 3., nan]])
    >>> y.tolist()
    ['yes', 'no']
    """
    feature_columns = list(feature_columns)
    if not feature_columns:
        raise ValueError("feature_columns must name at least one column")
    header = read_header(path, delimiter=delimiter)
    missing = [c for c in feature_columns + [target_column] if c not in header]
    if missing:
        raise ValueError(f"columns {missing} are not in the file header {header}")
    idx = [header.index(c) for c in feature_columns]
    X = load_csv(path, delimiter=delimiter, skip_header=1, usecols=idx)
    y = load_csv(path, delimiter=delimiter, skip_header=1, usecols=[header.index(target_column)],
                 dtype=str).ravel()
    return X.reshape(-1, len(idx)), y


def iter_chunks(X, y, chunk_size):
    """Yield consecutive ``(X_chunk, y_chunk)`` pairs, simulating a stream.

    Parameters
    ----------
    X : array_like, shape (n_samples, n_features)
    y : array_like, shape (n_samples,)
    chunk_size : int
        Rows per chunk; the last chunk may be smaller.

    Returns
    -------
    chunks : generator of (ndarray, ndarray)
        Views into X and y, in their original order. Inputs are validated
        immediately, not on the first ``next()``.

    Raises
    ------
    ValueError
        If lengths differ, X is not 2-D, or ``chunk_size`` < 1.

    Complexity
    ----------
    O(1) per chunk (slices are views).

    Examples
    --------
    >>> X = np.arange(10.0).reshape(5, 2)
    >>> [len(c) for c, _ in iter_chunks(X, np.arange(5), 2)]
    [2, 2, 1]
    """
    X = check_array(X, ensure_2d=True)
    y = np.asarray(y)
    check_same_length(X, y)
    bad_type = isinstance(chunk_size, bool) or not isinstance(chunk_size, (int, np.integer))
    if bad_type or chunk_size < 1:
        raise ValueError(f"chunk_size must be a positive integer; got {chunk_size!r}")

    def _chunks():
        for start in range(0, X.shape[0], chunk_size):  # one step per chunk
            yield X[start : start + chunk_size], y[start : start + chunk_size]

    return _chunks()