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
from numcompute.preprocessing import _check_numeric, _missing_mask, _safe_scale

from .stats import StreamingStats

__all__ = ["StandardScaler", "MinMaxScaler", "SimpleImputer", "OneHotEncoder"]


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

def _merge_counts(values, counts, new_values):
    """Add the occurrences in ``new_values`` to a (values, counts) table.

    Returns the merged (values, counts), with values sorted. Vectorised with
    one ``np.unique`` + ``np.bincount``; no loop over rows.
    """
    if values is None:
        return np.unique(new_values, return_counts=True)
    combined = np.concatenate([values.astype(object), new_values.astype(object)])
    weights = np.concatenate([counts, np.ones(new_values.shape[0], dtype=np.int64)])
    try:
        merged, inverse = np.unique(combined, return_inverse=True)
    except TypeError as exc:
        raise TypeError("a column mixes values that cannot be compared") from exc
    totals = np.bincount(inverse.ravel(), weights=weights, minlength=merged.shape[0])
    return merged.astype(values.dtype if values.dtype.kind != "O" else object), totals.astype(
        np.int64
    )


class SimpleImputer(_batch.SimpleImputer):
    """Fill missing values, with fill values updated chunk by chunk.

    ``"mean"``: running mean of the non-missing values (via StreamingStats).
    ``"most_frequent"``: running count of every value seen in each column;
      ties go to the smallest value, as in the batch imputer.
    ``"constant"``: ``fill_value`` (defaults to 0, or "missing" for strings).
    ``"median"``: batch ``fit`` only. An exact running median would need
      every value kept in memory, so ``partial_fit`` rejects it.

    Parameters
    ----------
    strategy : {"mean", "most_frequent", "constant", "median"}, default "mean"
    fill_value : scalar, optional
        Used with ``strategy="constant"``.
    missing_values : scalar, default np.nan
        What counts as missing, e.g. ``""`` for string columns.

    Attributes
    ----------
    statistics_ : ndarray, shape (n_features,)
        Current fill value per column. While a column has had only missing
        values its entry is NaN (mean) or None (most_frequent), and those
        cells stay missing in ``transform`` until real values arrive.
    n_features_in_ : int

    Raises
    ------
    ValueError
        Unknown strategy, ``partial_fit`` with ``"median"``, or a change in
        the number of columns.
    TypeError
        Non-numeric data with ``"mean"``.

    Complexity
    ----------
    ``partial_fit``: O(n * d) for mean/constant; O(d * (n + k) log(n + k))
    for most_frequent, where k is the number of distinct values kept per
    column. Memory O(d) (mean) or O(total distinct values) (most_frequent).

    Examples
    --------
    >>> imp = SimpleImputer(strategy="mean")
    >>> _ = imp.partial_fit([[1.0], [np.nan]]).partial_fit([[5.0]])
    >>> imp.transform([[np.nan]])
    array([[3.]])
    """

    def _reset(self):
        self._stats = None
        self._value_counts = None
        for name in ("statistics_", "n_features_in_"):
            self.__dict__.pop(name, None)

    def partial_fit(self, X, y=None):
        """Update the fill values with one chunk.

        Parameters
        ----------
        X : array_like, shape (n_samples, n_features)
            New rows; an empty chunk is a no-op.
        y : ignored

        Returns
        -------
        self : SimpleImputer
        """
        if self.strategy == "median":
            raise ValueError(
                "strategy='median' cannot be updated incrementally; "
                "use 'mean' or 'most_frequent' for streaming, or call fit"
            )
        if not hasattr(self, "_stats"):
            self._reset()
        X = self._validate(X)
        if hasattr(self, "n_features_in_"):
            self._check_n_features(X)
        if X.shape[0] == 0:
            return self
        mask = _missing_mask(X, self.missing_values)

        if self.strategy == "mean":
            if self._stats is None:
                self._stats = StreamingStats()
            self._stats.update(np.where(mask, np.nan, X))
            self.statistics_ = self._stats.mean
        elif self.strategy == "constant":
            self.statistics_ = self._constant_fill(X)
        else:  # most_frequent: one table of (values, counts) per column
            if self._value_counts is None:
                self._value_counts = [(None, None)] * X.shape[1]
            modes = []
            # The loop runs over features (columns), never over rows.
            for j in range(X.shape[1]):
                present = X[~mask[:, j], j]
                values, counts = self._value_counts[j]
                if present.size:
                    values, counts = _merge_counts(values, counts, present)
                    self._value_counts[j] = (values, counts)
                modes.append(None if values is None else values[np.argmax(counts)])
            self.statistics_ = np.array(modes, dtype=object if None in modes else X.dtype)
        self.n_features_in_ = X.shape[1]
        return self

    def fit(self, X, y=None):
        """Forget previous chunks and fit on X alone.

        Same rules as the batch SimpleImputer: a column that is entirely
        missing raises ValueError for mean/median/most_frequent.
        """
        self._reset()
        if self.strategy == "median":
            return super().fit(X, y)
        X = self._validate(X)
        if X.shape[0] == 0:
            raise ValueError(f"SimpleImputer.fit requires at least one sample; got {X.shape}")
        self.partial_fit(X)
        if self.strategy != "constant":
            empty = np.flatnonzero(_missing_mask(X, self.missing_values).all(axis=0))
            if empty.size:
                raise ValueError(
                    f"column(s) {empty.tolist()} contain only missing values; "
                    "use strategy='constant'"
                )
        return self

    def transform(self, X):
        """Fill missing cells with the current ``statistics_``.

        Columns whose fill value is not known yet keep their missing cells.
        """
        self._check_is_fitted("statistics_")
        X = self._validate(X)
        self._check_n_features(X)
        mask = _missing_mask(X, self.missing_values)
        known = np.array([v is not None and v == v for v in self.statistics_])  # v == v: not NaN
        fill = mask & known[np.newaxis, :]
        out = np.where(fill, self.statistics_[np.newaxis, :], X)
        return out.astype(X.dtype) if X.dtype.kind in "fUS" else out


class OneHotEncoder(_batch.OneHotEncoder):
    """One-hot encoder whose categories grow as new chunks arrive.

    New categories are appended to the end of each column's list, in sorted
    order within the chunk that introduced them. Existing output columns
    therefore never move: column ``i`` keeps the same meaning for the whole
    stream, and only new columns are added on the right of that feature's
    block.

    Parameters
    ----------
    handle_unknown : {"error", "ignore"}, default "error"
        For ``transform``: raise on a category never seen by ``partial_fit``,
        or encode it as all zeros.

    Attributes
    ----------
    categories_ : list of ndarray
        Categories of each column in order of first appearance.
    n_features_in_ : int

    Raises
    ------
    ValueError
        NaN in a chunk, a bad ``handle_unknown``, or a change in the number
        of columns.
    TypeError
        If a column mixes values that cannot be compared.

    Complexity
    ----------
    ``partial_fit``: O(d * (n log n + k)) for k known categories per column;
    ``transform``: O(n * K) for K categories in total.

    Examples
    --------
    >>> enc = OneHotEncoder()
    >>> _ = enc.partial_fit([["red"], ["blue"]])
    >>> _ = enc.partial_fit([["green"], ["red"]])
    >>> enc.categories_[0].tolist()
    ['blue', 'red', 'green']
    >>> enc.transform([["green"]])
    array([[0., 0., 1.]])
    """

    def partial_fit(self, X, y=None):
        """Add any new categories found in one chunk.

        Parameters
        ----------
        X : array_like, shape (n_samples, n_features)
            Categorical rows (strings or numbers); an empty chunk is a no-op.
        y : ignored

        Returns
        -------
        self : OneHotEncoder
        """
        X = self._validate(X)
        if hasattr(self, "categories_"):
            self._check_n_features(X)
        if X.shape[0] == 0:
            return self
        first = not hasattr(self, "categories_")
        categories = [] if first else list(self.categories_)
        # The loop runs over features (columns), never over rows.
        for j in range(X.shape[1]):
            try:
                seen_now = np.unique(X[:, j])
            except TypeError as exc:
                raise TypeError(f"column {j} mixes values that cannot be compared") from exc
            if first:
                categories.append(seen_now)
                continue
            known = categories[j]
            new = seen_now[~np.isin(seen_now, known)]
            if new.size:
                kinds_ok = known.dtype.kind != "O" and new.dtype.kind != "O"
                dtype = np.result_type(known.dtype, new.dtype) if kinds_ok else object
                categories[j] = np.concatenate([known.astype(dtype), new.astype(dtype)])
        self.categories_ = categories
        self.n_features_in_ = X.shape[1]
        return self

    def fit(self, X, y=None):
        """Forget previous chunks and fit on X alone (categories sorted, as in batch)."""
        self.__dict__.pop("categories_", None)
        self.__dict__.pop("n_features_in_", None)
        X = self._validate(X)
        if X.shape[0] == 0:
            raise ValueError(f"OneHotEncoder.fit requires at least one sample; got {X.shape}")
        return self.partial_fit(X)

    @property
    def n_output_features_(self):
        """int: current number of one-hot output columns."""
        self._check_is_fitted("categories_")
        return int(sum(c.shape[0] for c in self.categories_))