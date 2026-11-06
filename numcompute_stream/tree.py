"""Decision tree classifier with buffered retraining for streaming data.

This module builds a classification tree from scratch, following the course's
classification-tree notes: try every question, keep the one with the biggest
information gain, split, and repeat on each side until a stop rule fires.

Two things are generalised from the notes' yes/no version:

* Features are continuous. A question is ``X[:, f] <= threshold``, with
  thresholds at midpoints between consecutive distinct values.
* There can be any number of classes; labels are encoded to 0..k-1.

Impurity (both rulers from the notes, for class proportions p):

    gini(p)    = 1 - sum(p**2)            # 0 when pure, 0.5 max for 2 classes
    entropy(p) = -sum(p * log2(p))        # 0 when pure, 1 bit max for 2 classes
    gain       = I(parent) - (n_left * I(left) + n_right * I(right)) / n

The best-split search is vectorised: each feature is sorted once and the
class counts on the left of every possible threshold come from one
cumulative sum, so all thresholds of a feature are scored in one NumPy call.
The only Python loop runs over features.
"""

import numpy as np

__all__ = ["gini", "entropy", "best_split"]

_CRITERIA = ("gini", "entropy")


# Impurity


def _impurity_from_counts(counts, criterion):
    """Impurity of every row of a class-count array.

    Parameters
    ----------
    counts : ndarray, shape (..., n_classes)
        Number of samples of each class; the last axis holds the classes.
    criterion : {'gini', 'entropy'}

    Returns
    -------
    impurity : ndarray, shape counts.shape[:-1]
        0.0 for groups with no samples.
    """
    counts = np.asarray(counts, dtype=np.float64)
    total = counts.sum(axis=-1, keepdims=True)
    p = counts / np.where(total == 0, 1.0, total)
    nonempty = total[..., 0] > 0
    if criterion == "gini":
        return np.where(nonempty, 1.0 - np.sum(p * p, axis=-1), 0.0)
    logp = np.log2(np.where(p > 0, p, 1.0))
    return np.where(nonempty, -np.sum(p * logp, axis=-1), 0.0) + 0.0  


def _class_counts(y):
    """Validate integer-coded labels and return their counts."""
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError(f"y must be 1-D; got shape {y.shape}")
    if y.size == 0:
        return np.zeros(0)
    if y.dtype.kind not in "iub" or y.min() < 0:
        raise ValueError("y must contain non-negative integer class codes (0..k-1)")
    return np.bincount(y)


def gini(y):
    """Gini impurity ``1 - sum(p**2)`` of a label vector.

    Parameters
    ----------
    y : array_like of int, shape (n_samples,)
        Class codes 0..k-1.

    Returns
    -------
    impurity : float
        0.0 for a pure (or empty) group; ``1 - 1/k`` for k equal classes.

    Raises
    ------
    ValueError
        If y is not 1-D or holds negative / non-integer codes.

    Complexity
    ----------
    Time O(n + k); space O(k).

    Examples
    --------
    >>> gini([0, 0, 1, 1])
    0.5
    >>> gini([1, 1, 1])
    0.0
    """
    return float(_impurity_from_counts(_class_counts(y), "gini"))


def entropy(y):
    """Entropy ``-sum(p * log2(p))`` of a label vector, in bits.

    Parameters
    ----------
    y : array_like of int, shape (n_samples,)
        Class codes 0..k-1.

    Returns
    -------
    impurity : float
        0.0 for a pure (or empty) group; ``log2(k)`` for k equal classes.

    Raises
    ------
    ValueError
        If y is not 1-D or holds negative / non-integer codes.

    Complexity
    ----------
    Time O(n + k); space O(k).

    Examples
    --------
    >>> entropy([0, 0, 1, 1])
    1.0
    >>> entropy([0, 0, 0])
    0.0
    """
    return float(_impurity_from_counts(_class_counts(y), "entropy"))


# Best split


def _midpoints(low, high):
    """Thresholds halfway between consecutive distinct values, without overflow."""
    mid = low / 2 + high / 2

    return np.where(mid >= high, low, mid)


def best_split(X, y, n_classes, criterion="gini", features=None):
    """Find the question ``X[:, f] <= threshold`` with the largest gain.

    For every candidate feature, the non-missing rows are sorted by value and
    a cumulative sum of one-hot labels gives the class counts left of every
    threshold at once. Rows where the feature is NaN are tried on both sides,
    and the better side is remembered as ``missing_left``.

    Ties are broken deterministically: among equal gains (to within 1e-12),
    the lowest feature index wins, then the lowest threshold.

    Parameters
    ----------
    X : ndarray of float, shape (n_samples, n_features)
        Feature matrix; NaN marks a missing value.
    y : ndarray of int, shape (n_samples,)
        Class codes 0..n_classes-1.
    n_classes : int
        Number of classes k.
    criterion : {'gini', 'entropy'}, default 'gini'
    features : array_like of int, optional
        Column indices to consider (for ``max_features``); all by default.

    Returns
    -------
    split : dict or None
        ``{'feature', 'threshold', 'gain', 'missing_left'}`` for the best
        split, or None when no split has positive gain (pure node, constant
        features, or fewer than 2 samples).

    Raises
    ------
    ValueError
        If ``criterion`` is unknown or shapes do not match.

    Complexity
    ----------
    Time O(m * n log n + m * n * k) for m candidate features; space O(n * k).

    Examples
    --------
    >>> X = np.array([[1.0], [2.0], [8.0], [9.0]])
    >>> split = best_split(X, np.array([0, 0, 1, 1]), n_classes=2)
    >>> split["feature"], split["threshold"], split["gain"]
    (0, 5.0, 0.5)
    """
    if criterion not in _CRITERIA:
        raise ValueError(f"criterion must be one of {_CRITERIA}; got {criterion!r}")
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    if X.ndim != 2 or y.shape != (X.shape[0],):
        raise ValueError(f"X must be (n, d) and y (n,); got {X.shape} and {y.shape}")
    n = X.shape[0]
    if n < 2:
        return None
    onehot = np.eye(n_classes, dtype=np.float64)[y]  # (n, k)
    parent_counts = onehot.sum(axis=0)
    parent = _impurity_from_counts(parent_counts, criterion)
    if parent == 0.0:
        return None  # already pure
    features = np.arange(X.shape[1]) if features is None else np.asarray(features)

    best = None
    best_gain = 1e-12  
    for f in features:  
        column = X[:, f]
        missing = np.isnan(column)
        values = column[~missing]
        if values.shape[0] < 2:
            continue
        order = np.argsort(values, kind="stable")
        v = values[order]
        distinct = v[1:] != v[:-1]  # a threshold between v[i] and v[i+1]
        if not distinct.any():
            continue  # constant feature
        sorted_onehot = onehot[~missing][order]
        left = np.cumsum(sorted_onehot, axis=0)[:-1]  # counts left of each threshold, (m-1, k)
        right = sorted_onehot.sum(axis=0) - left
        nan_counts = onehot[missing].sum(axis=0)

        # Try the NaN rows on the left and on the right; keep the better side.
        options = []
        for nan_left in (True, False):
            l_counts = left + nan_counts if nan_left else left
            r_counts = right if nan_left else right + nan_counts
            n_l, n_r = l_counts.sum(axis=1), r_counts.sum(axis=1)
            child = (
                n_l * _impurity_from_counts(l_counts, criterion)
                + n_r * _impurity_from_counts(r_counts, criterion)
            ) / n
            options.append(np.where(distinct, parent - child, -np.inf))
        gains = np.maximum(options[0], options[1])
        i = int(np.argmax(gains))  # argmax returns the first (lowest) threshold on ties
        if gains[i] > best_gain + 1e-12:
            best_gain = float(gains[i])
            best = {
                "feature": int(f),
                "threshold": float(_midpoints(v[i], v[i + 1])),
                "gain": best_gain,
                # Ties between the two sides go left; with no NaNs this is irrelevant.
                "missing_left": bool(options[0][i] >= options[1][i]),
            }
    return best