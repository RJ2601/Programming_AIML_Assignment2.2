"""Streaming preprocessing: scalers, imputer and one-hot encoder with partial_fit.

Each class extends the matching NumCompute transformer, so transform,
fit_transform, inverse_transform and the fitted attributes behave
exactly as before. What is new is ``partial_fit(X_chunk)``: the statistics
are kept as running summaries and refreshed after every chunk, so the
transformer is always ready to ``transform`` using everything seen so far.

fit(X) is defined as ``reset`` followed by one partial_fit(X), so
batch and streaming training share one code path.

Inputs are 2-D, shape (n_samples, n_features); statistics are per column
(axis 0). NaNs are ignored while learning and stay NaN in transform.
"""

import numpy as np

from numcompute import preprocessing as _batch
from numcompute.preprocessing import _check_numeric, _safe_scale

from .stats import StreamingStats

__all__ = ["StandardScaler", "MinMaxScaler"]


class StandardScaler(_batch.StandardScaler):
    """Standardise each column to mean 0 and std 1, learnt incrementally.

    The running mean and variance come from :class:`StreamingStats`, which
    merges chunks with the parallel Welford (Chan) update, so the result is
    the same as fitting on all chunks at once.

    Parameters
    ----------
    with_mean : bool, default True
        Subtract the column mean.
    with_std : bool, default True
        Divide by the column standard deviation (population, ddof=0).

    Attributes
    ----------
    mean_ : ndarray, shape (n_features,)
    var_ : ndarray, shape (n_features,)
    scale_ : ndarray, shape (n_features,)
        Standard deviation, with 1.0 for constant or all-NaN columns, so a
        zero-variance chunk never causes division by zero.
    n_samples_seen_ : ndarray of int, shape (n_features,)
        Non-NaN values per column, across all chunks.
    n_features_in_ : int

    Raises
    ------
    TypeError
        If a chunk is not numeric.
    ValueError
        If a chunk is not 2-D, contains inf, or its column count changes.
    NotFittedError
        If transform is called before any non-empty chunk was seen.

    Complexity
    ----------
    partial_fit: O(n * d) time per (n, d) chunk; O(d) retained memory.

    Examples
    --------
    >>> scaler = StandardScaler()
    >>> _ = scaler.partial_fit([[1.0], [3.0]]).partial_fit([[5.0]])
    >>> scaler.mean_, scaler.scale_.round(4)
    (array([3.]), array([1.633]))
    """

    def _reset(self):
        self._stats = StreamingStats()
        for name in ("mean_", "var_", "scale_", "n_samples_seen_", "n_features_in_"):
            self.__dict__.pop(name, None)

    def partial_fit(self, X, y=None):
        """Update the running statistics with one chunk.

        Parameters
        ----------
        X : array_like, shape (n_samples, n_features)
            New rows. An empty chunk is a no-op.
        y : ignored

        Returns
        -------
        self : StandardScaler
        """
        if not hasattr(self, "_stats"):
            self._reset()
        X = _check_numeric(X)
        self._stats.update(X)
        if self._stats.n_features_ is None:  # nothing seen yet
            return self
        count = self._stats.count
        seen = count > 0
        mean = np.where(seen, self._stats.mean, 0.0)
        var = np.where(seen, self._stats.variance, 0.0)
        std = np.sqrt(var)
        d = self._stats.n_features_
        self.n_features_in_ = d
        self.n_samples_seen_ = count
        self.var_ = var
        self.mean_ = mean if self.with_mean else np.zeros(d)
        self.scale_ = _safe_scale(std, mean) if self.with_std else np.ones(d)
        return self

    def fit(self, X, y=None):
        """Forget previous chunks and fit on X alone (``reset`` + ``partial_fit``)."""
        X = _check_numeric(X)
        if X.shape[0] == 0:
            raise ValueError(f"StandardScaler.fit requires at least one sample; got {X.shape}")
        self._reset()
        return self.partial_fit(X)


class MinMaxScaler(_batch.MinMaxScaler):
    """Scale each column into ``feature_range`` using the running min and max.

    The minimum and maximum only ever widen as chunks arrive, so values seen
    earlier always stay inside ``feature_range``; values in a later chunk can
    fall outside it until the scaler is updated with that chunk (use
    ``clip=True`` to clip them).

    Parameters
    ----------
    feature_range : (lo, hi), default (0, 1)
        Finite numbers with lo < hi.
    clip : bool, default False
        Clip transformed values into ``feature_range``.

    Attributes
    ----------
    data_min_, data_max_ : ndarray, shape (n_features,)
        Running extremes; NaN for a column that has only been NaN.
    data_range_ : ndarray, shape (n_features,)
    n_features_in_ : int

    Raises
    ------
    TypeError
        If a chunk is not numeric.
    ValueError
        If ``feature_range`` is invalid, or a chunk is not 2-D, contains inf,
        or changes its column count.
    NotFittedError
        If ``transform`` is called before any non-empty chunk was seen.

    Complexity
    ----------
    ``partial_fit``: O(n * d) time per (n, d) chunk; O(d) retained memory.

    Examples
    --------
    >>> mm = MinMaxScaler()
    >>> _ = mm.partial_fit([[2.0], [4.0]]).partial_fit([[0.0]])
    >>> mm.transform([[1.0], [4.0]])
    array([[0.25],
           [1.  ]])
    """

    def _reset(self):
        self._stats = StreamingStats()
        for name in ("data_min_", "data_max_", "data_range_", "_half_range", "n_features_in_"):
            self.__dict__.pop(name, None)

    def partial_fit(self, X, y=None):
        """Widen the running min/max with one chunk.

        Parameters
        ----------
        X : array_like, shape (n_samples, n_features)
            New rows. An empty chunk is a no-op.
        y : ignored

        Returns
        -------
        self : MinMaxScaler
        """
        self._range()
        if not hasattr(self, "_stats"):
            self._reset()
        X = _check_numeric(X)
        self._stats.update(X)
        if self._stats.n_features_ is None:
            return self
        data_min, data_max = self._stats.minimum, self._stats.maximum
        has_data = self._stats.count > 0
        self.data_min_ = data_min
        self.data_max_ = data_max
        # Same overflow-safe halves as the batch MinMaxScaler uses in transform.
        self._half_range = np.where(has_data, data_max / 2 - data_min / 2, 0.0)
        with np.errstate(over="ignore", invalid="ignore"):
            self.data_range_ = data_max - data_min
        self.n_features_in_ = self._stats.n_features_
        return self

    def fit(self, X, y=None):
        """Forget previous chunks and fit on X alone (``reset`` + ``partial_fit``)."""
        self._range()
        X = _check_numeric(X)
        if X.shape[0] == 0:
            raise ValueError(f"MinMaxScaler.fit requires at least one sample; got {X.shape}")
        self._reset()
        return self.partial_fit(X)