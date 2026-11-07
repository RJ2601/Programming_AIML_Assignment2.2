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

import time

import numpy as np

from numcompute.pipeline import BaseEstimator
from numcompute.utils import check_array, check_labels, check_same_length

__all__ = ["gini", "entropy", "best_split", "DecisionTreeClassifier"]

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


# Decision tree classifier

def _check_positive_int(value, name, minimum, allow_none=False):
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}; got {value!r}")
    return int(value)


class DecisionTreeClassifier(BaseEstimator):
    """Classification tree built from scratch with NumPy.

    The tree is grown top-down with :func:`best_split`. A node becomes a leaf
    when any stop rule fires: it is pure, it reached ``max_depth``, it has
    fewer than ``min_samples_split`` samples, or no split improves impurity.

    The fitted tree is stored as flat arrays (one entry per node) instead of
    linked node objects, so ``predict`` can move every row down the tree at
    the same time: the only loop is over depth levels, not over rows.

    Parameters
    ----------
    max_depth : int or None, default None
        Maximum depth (the root is depth 0). None grows until the leaves are
        pure or too small.
    min_samples_split : int, default 2
        A node needs at least this many samples to be split.
    max_features : int, float, {'sqrt', 'log2'} or None, default None
        Features tried at each split: an int count, a float fraction of all
        features, sqrt/log2 of the feature count, or all features (None).
        The subset is drawn at random per node using ``random_state``.
    criterion : {'gini', 'entropy'}, default 'gini'
        Impurity measure.
    random_state : int or None, default None
        Seed for the ``max_features`` sampling, for reproducible trees
            buffer_size : int, default 500
        Used by ``partial_fit``: chunks are buffered until at least this many
        samples have arrived, then the tree is retrained on the buffer and
        the buffer is cleared..

    Attributes
    ----------
    classes_ : ndarray, shape (n_classes,)
        Sorted class labels (any label type).
    n_features_in_ : int
    n_nodes_ : int
    depth_ : int
        Depth of the deepest leaf.
    feature_ : ndarray of int, shape (n_nodes,)
        Feature tested at each node; -1 for leaves.
    threshold_ : ndarray of float, shape (n_nodes,)
        Rows with ``x[feature] <= threshold`` go left.
    missing_left_ : ndarray of bool, shape (n_nodes,)
        Where rows with a NaN in the tested feature go.
    children_left_, children_right_ : ndarray of int, shape (n_nodes,)
        Child node ids; -1 for leaves.
    value_ : ndarray of float, shape (n_nodes, n_classes)
        Training class counts reaching each node.

    Raises
    ------
    ValueError
        Invalid hyperparameters, empty or mismatched X/y, infinite values, or
        a feature-count mismatch at predict time.
    NotFittedError
        If ``predict`` is called before the tree has been trained.

    Complexity
    ----------
    ``fit``: about O(m * n log n * depth) for m tried features and n samples.
    ``predict``: O(n * depth) time, O(n) extra space.

    Examples
    --------
    >>> X = np.array([[1.0], [2.0], [8.0], [9.0]])
    >>> tree = DecisionTreeClassifier(max_depth=2).fit(X, ["no", "no", "yes", "yes"])
    >>> tree.predict([[0.0], [10.0]])
    array(['no', 'yes'], dtype='<U3')
    >>> tree.n_nodes_, tree.depth_
    (3, 1)
    """

    def __init__(self, max_depth=None, min_samples_split=2, max_features=None,
                  criterion="gini", random_state=None, buffer_size=500):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.criterion = criterion
        self.random_state = random_state
        self.buffer_size = buffer_size

    #  validation

    def _validate_params(self):
        _check_positive_int(self.max_depth, "max_depth", 0, allow_none=True)
        _check_positive_int(self.min_samples_split, "min_samples_split", 2)
        _check_positive_int(self.buffer_size, "buffer_size", 1)
        if self.criterion not in _CRITERIA:
            raise ValueError(f"criterion must be one of {_CRITERIA}; got {self.criterion!r}")

    def _n_features_to_try(self, d):
        mf = self.max_features
        if mf is None:
            return d
        if mf == "sqrt":
            return max(1, int(np.sqrt(d)))
        if mf == "log2":
            return max(1, int(np.log2(d))) if d > 1 else 1
        if isinstance(mf, (float, np.floating)) and not isinstance(mf, bool):
            if not 0.0 < mf <= 1.0:
                raise ValueError(f"max_features as a float must be in (0, 1]; got {mf}")
            return max(1, int(mf * d))
        if isinstance(mf, (int, np.integer)) and not isinstance(mf, bool):
            if not 1 <= mf <= d:
                raise ValueError(f"max_features must be between 1 and {d}; got {mf}")
            return int(mf)
        raise ValueError(f"max_features must be None, int, float, 'sqrt' or 'log2'; got {mf!r}")

    @staticmethod
    def _check_X(X):
        return check_array(X, ensure_2d=True, dtype=np.float64, allow_inf=False)

    #  fit

    def fit(self, X, y):
        """Train a new tree from scratch on X and y.

        Parameters
        ----------
        X : array_like, shape (n_samples, n_features)
            Numeric features; NaN means missing, infinity is rejected.
        y : array_like, shape (n_samples,)
            Class labels (numbers, booleans or strings).

        Returns
        -------
        self : DecisionTreeClassifier
        """
        self._validate_params()
        X = self._check_X(X)
        y = check_labels(y)
        check_same_length(X, y)
        if X.shape[0] == 0:
            raise ValueError("fit needs at least one sample")
        classes, codes = np.unique(y, return_inverse=True)
        self._clear_buffer()
        self._grow(X, codes.ravel(), classes)
        return self

    def _grow(self, X, codes, classes):
        """Build the flat node arrays with an explicit stack (depth-first)."""
        k = classes.shape[0]
        n_try = self._n_features_to_try(X.shape[1])
        rng = np.random.default_rng(self.random_state)
        max_depth = np.inf if self.max_depth is None else self.max_depth

        feature, threshold, missing_left, left, right, value = [], [], [], [], [], []

        def new_node(idx):
            feature.append(-1)
            threshold.append(np.nan)
            missing_left.append(True)
            left.append(-1)
            right.append(-1)
            value.append(np.bincount(codes[idx], minlength=k))
            return len(feature) - 1

        depth_reached = 0
        stack = [(new_node(np.arange(X.shape[0])), np.arange(X.shape[0]), 0)]
        # This loop visits nodes (at most 2n - 1 of them); the work inside each
        # visit is vectorised.
        while stack:
            node, idx, depth = stack.pop()
            depth_reached = max(depth_reached, depth)
            if depth >= max_depth or idx.shape[0] < self.min_samples_split:
                continue
            if n_try < X.shape[1]:
                features = np.sort(rng.choice(X.shape[1], size=n_try, replace=False))
            else:
                features = None
            split = best_split(X[idx], codes[idx], k, self.criterion, features)
            if split is None:
                continue
            column = X[idx, split["feature"]]
            go_left = (column <= split["threshold"]) | (np.isnan(column) & split["missing_left"])
            feature[node] = split["feature"]
            threshold[node] = split["threshold"]
            missing_left[node] = split["missing_left"]
            left[node] = new_node(idx[go_left])
            right[node] = new_node(idx[~go_left])
            stack.append((right[node], idx[~go_left], depth + 1))
            stack.append((left[node], idx[go_left], depth + 1))

        self.classes_ = classes
        self.n_features_in_ = X.shape[1]
        self.feature_ = np.array(feature, dtype=np.int64)
        self.threshold_ = np.array(threshold, dtype=np.float64)
        self.missing_left_ = np.array(missing_left, dtype=bool)
        self.children_left_ = np.array(left, dtype=np.int64)
        self.children_right_ = np.array(right, dtype=np.int64)
        self.value_ = np.array(value, dtype=np.float64)
        self.n_nodes_ = len(feature)
        self.depth_ = depth_reached

    #  predict

    def _leaves(self, X):
        """Leaf id reached by every row, moving all rows down level by level."""
        self._check_is_fitted("feature_")
        X = self._check_X(X)
        self._check_n_features(X)
        node = np.zeros(X.shape[0], dtype=np.int64)
        rows = np.arange(X.shape[0])
        for _ in range(self.depth_):  # loop over depth levels, never over rows
            active = self.feature_[node] >= 0
            if not active.any():
                break
            r, nd = rows[active], node[active]
            x = X[r, self.feature_[nd]]
            go_left = (x <= self.threshold_[nd]) | (np.isnan(x) & self.missing_left_[nd])
            node[active] = np.where(go_left, self.children_left_[nd], self.children_right_[nd])
        return node

    def predict_proba(self, X):
        """Class probabilities from the training class counts in each leaf.

        Parameters
        ----------
        X : array_like, shape (n_samples, n_features)

        Returns
        -------
        proba : ndarray of float64, shape (n_samples, n_classes)
            Columns follow ``classes_``; each row sums to 1.
        """
        counts = self.value_[self._leaves(X)]
        return counts / counts.sum(axis=1, keepdims=True)

    def predict(self, X):
        """Predicted class labels.

        Parameters
        ----------
        X : array_like, shape (n_samples, n_features)
            NaNs follow each node's learnt ``missing_left_`` direction.

        Returns
        -------
        y_pred : ndarray, shape (n_samples,)
            Labels from ``classes_``; a tie in a leaf goes to the class that
            comes first in ``classes_``.
        """
        leaves = self._leaves(X)  # checks fitted state first
        return self.classes_[np.argmax(self.value_[leaves], axis=1)]


    #  streaming

    def _clear_buffer(self):
        self._buffer_X = []
        self._buffer_y = []
        self._buffer_n = 0

    @property
    def buffer_count_(self):
        """int: samples currently waiting in the buffer."""
        return getattr(self, "_buffer_n", 0)

    def partial_fit(self, X, y):
        """Add a chunk to the buffer; retrain once it holds ``buffer_size`` samples.

        Each call appends the chunk to an internal buffer. When the buffer
        holds at least ``buffer_size`` samples, a new tree is trained from
        scratch on the buffered data only, and the buffer is cleared. Until
        then, ``predict`` keeps using the most recently trained tree.

        Parameters
        ----------
        X : array_like, shape (n_samples, n_features)
            New rows; NaN allowed, infinity rejected. An empty chunk is a no-op.
        y : array_like, shape (n_samples,)
            Labels of the new rows.

        Returns
        -------
        self : DecisionTreeClassifier

        Raises
        ------
        TypeError
            If the chunk's label type (numeric vs string) differs from
            earlier chunks.
        ValueError
            Invalid hyperparameters, mismatched lengths, or a feature count
            that differs from earlier chunks or from the current tree.

        Notes
        -----
        Attributes updated here: ``n_retrains_``, ``n_samples_seen_``,
        ``last_retrain_seconds_`` and ``retrain_seconds_`` (one entry per
        retrain).

        Complexity
        ----------
        Appending is O(n) per chunk; a retrain costs one ``fit`` on about
        ``buffer_size`` samples. Memory is O(buffer_size * n_features).
        """
        self._validate_params()
        if not hasattr(self, "n_retrains_"):  # first streaming call
            self._clear_buffer()
            self.n_retrains_ = 0
            self.n_samples_seen_ = 0
            self.retrain_seconds_ = []
        X = self._check_X(X)
        y = check_labels(y)
        check_same_length(X, y)
        if X.shape[0] == 0:
            return self
        expected = (
            self._buffer_X[0].shape[1] if self._buffer_X
            else getattr(self, "n_features_in_", X.shape[1])
        )
        if X.shape[1] != expected:
            raise ValueError(f"X has {X.shape[1]} features; earlier chunks had {expected}")
        if self._buffer_y and (self._buffer_y[0].dtype.kind in "USO") != (y.dtype.kind in "USO"):
            raise TypeError("labels must stay all-numeric or all-string across chunks")

        self._buffer_X.append(X)
        self._buffer_y.append(y)
        self._buffer_n += X.shape[0]
        self.n_samples_seen_ += X.shape[0]
        if self._buffer_n >= self.buffer_size:
            self._retrain()
        return self

    def flush(self):
        """Retrain now on whatever is in the buffer (e.g. at the end of a stream).

        Returns
        -------
        self : DecisionTreeClassifier
            Unchanged if the buffer is empty.
        """
        if self.buffer_count_ > 0:
            self._retrain()
        return self

    def _retrain(self):
        X = np.concatenate(self._buffer_X, axis=0)
        y = np.concatenate(self._buffer_y, axis=0)
        start = time.perf_counter()
        classes, codes = np.unique(y, return_inverse=True)
        self._grow(X, codes.ravel(), classes)
        elapsed = time.perf_counter() - start
        self._clear_buffer()
        self.n_retrains_ += 1
        self.last_retrain_seconds_ = elapsed
        self.retrain_seconds_.append(elapsed)