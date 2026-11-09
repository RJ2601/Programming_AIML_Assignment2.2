"""Chunk-based statistics for streaming data.

``StreamingStats`` keeps per-column summaries (count, mean, centred second
moment, minimum, maximum) that are updated one chunk at a time, so the full
data never has to be held in memory. Each chunk is reduced with vectorised
NumPy calls and then merged into the running state with the parallel
form of Welford's algorithm:

    n     = n_a + n_b
    delta = mean_b - mean_a
    mean  = mean_a + delta * n_b / n
    M2    = M2_a + M2_b + delta**2 * n_a * n_b / n

This is numerically stable (no ``sum(x**2) - n * mean**2`` cancellation), and
the result does not depend on how the data was split into chunks.

``StreamingHistogram`` counts values into fixed bins chunk by chunk, either
over the whole stream or over a sliding window of the most recent chunks, and
answers quantile queries from those counts.

Axis convention: a chunk has shape ``(n_samples, n_features)`` and statistics
are always taken along axis 0, one value per column. A 1-D chunk is treated as
a single column. NaNs are ignored per column, so every column keeps its own
count.
"""

from collections import deque

import numpy as np

from numcompute.utils import check_array

__all__ = ["StreamingStats", "update_stats", "StreamingHistogram"]


def _as_chunk(X_chunk):
    X = check_array(X_chunk, dtype=np.float64, allow_inf=False)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2:
        raise ValueError(f"X_chunk must be 1-D or 2-D; got shape {X.shape}")
    return X


class StreamingStats:
    """Running per-column mean, variance, minimum and maximum.

    Parameters
    ----------
    ddof : int, default 0
        Delta degrees of freedom for ``variance`` and ``std``: 0 for the
        population estimate, 1 for the sample estimate.

    Attributes
    ----------
    n_features_ : int or None
        Number of columns, fixed by the first non-empty chunk.
    n_chunks_ : int
        Number of chunks passed to ``update``.

    Raises
    ------
    ValueError
        If ``ddof`` is negative, or a later chunk has a different number of
        columns from the first.

    Complexity
    ----------
    ``update`` is O(n * d) time and O(n * d) temporary space for an (n, d)
    chunk; the retained state is O(d), independent of the stream length.

    Examples
    --------
    >>> s = StreamingStats()
    >>> _ = s.update([[1.0, 10.0], [3.0, 10.0]])
    >>> _ = s.update([[5.0, 10.0]])
    >>> s.mean
    array([ 3., 10.])
    >>> s.variance
    array([2.66666667, 0.        ])
    """

    def __init__(self, ddof=0):
        if isinstance(ddof, bool) or not isinstance(ddof, (int, np.integer)) or ddof < 0:
            raise ValueError(f"ddof must be a non-negative integer; got {ddof!r}")
        self.ddof = int(ddof)
        self.reset()

    # ------------------------------------------------------------------ state

    def reset(self):
        """Forget everything seen so far and return self."""
        self.n_features_ = None
        self.n_chunks_ = 0
        self._count = None
        self._mean = None
        self._m2 = None
        self._min = None
        self._max = None
        return self

    def _init_state(self, d):
        self.n_features_ = d
        self._count = np.zeros(d, dtype=np.int64)
        self._mean = np.zeros(d)
        self._m2 = np.zeros(d)
        self._min = np.full(d, np.inf)
        self._max = np.full(d, -np.inf)

    # ----------------------------------------------------------------- update

    def update(self, X_chunk):
        """Merge one chunk into the running statistics.

        Parameters
        ----------
        X_chunk : array_like, shape (n_samples, n_features) or (n_samples,)
            New rows. NaNs are ignored per column; infinities are rejected.
            An empty chunk (0 rows) is a no-op.

        Returns
        -------
        self : StreamingStats

        Raises
        ------
        TypeError
            If the chunk is not real numeric.
        ValueError
            If the chunk is not 1-D/2-D, contains infinity, or its column count
            differs from earlier chunks.
        """
        X = _as_chunk(X_chunk)
        self.n_chunks_ += 1
        if self.n_features_ is None:
            if X.shape[0] == 0:
                return self
            self._init_state(X.shape[1])
        elif X.shape[1] != self.n_features_:
            raise ValueError(
                f"X_chunk has {X.shape[1]} columns; expected {self.n_features_}"
            )
        if X.shape[0] == 0:
            return self

        valid = ~np.isnan(X)
        n_b = valid.sum(axis=0)
        has_data = n_b > 0
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_b = np.where(has_data, np.nansum(X, axis=0) / np.maximum(n_b, 1), 0.0)
            dev = np.where(valid, X - mean_b, 0.0)
        m2_b = np.sum(dev * dev, axis=0)

        n_a = self._count
        n = n_a + n_b
        safe_n = np.maximum(n, 1)
        delta = mean_b - self._mean
        self._mean = np.where(has_data, self._mean + delta * (n_b / safe_n), self._mean)
        self._m2 = np.where(has_data, self._m2 + m2_b + delta**2 * (n_a * n_b / safe_n), self._m2)
        self._count = n
        # fmin/fmax ignore NaN; columns that are all-NaN in this chunk stay unchanged.
        self._min = np.fmin(self._min, np.nanmin(np.where(valid, X, np.inf), axis=0))
        self._max = np.fmax(self._max, np.nanmax(np.where(valid, X, -np.inf), axis=0))
        return self

    def update_stats(self, X_chunk):
        """Alias of :meth:`update`, matching the assignment's API name."""
        return self.update(X_chunk)

    def merge(self, other):
        """Combine another StreamingStats into this one (in place).

        Parameters
        ----------
        other : StreamingStats
            Summary of a different part of the stream. It is not modified.

        Returns
        -------
        self : StreamingStats

        Raises
        ------
        TypeError
            If ``other`` is not a StreamingStats.
        ValueError
            If the two summaries have different numbers of columns.
        """
        if not isinstance(other, StreamingStats):
            raise TypeError(f"other must be a StreamingStats; got {type(other).__name__}")
        if other.n_features_ is None:
            return self
        if self.n_features_ is None:
            self._init_state(other.n_features_)
        elif other.n_features_ != self.n_features_:
            raise ValueError(
                f"cannot merge {other.n_features_} columns into {self.n_features_}"
            )
        n_a, n_b = self._count, other._count
        n = n_a + n_b
        safe_n = np.maximum(n, 1)
        delta = other._mean - self._mean
        self._mean = self._mean + delta * (n_b / safe_n)
        self._m2 = self._m2 + other._m2 + delta**2 * (n_a * n_b / safe_n)
        self._count = n
        self._min = np.fmin(self._min, other._min)
        self._max = np.fmax(self._max, other._max)
        self.n_chunks_ += other.n_chunks_
        return self

    # ------------------------------------------------------------- read-outs

    def _per_column(self, values, need):
        """Return ``values`` with NaN where a column has fewer than ``need`` samples."""
        if self.n_features_ is None:
            return np.array([])
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self._count >= need, values, np.nan)

    @property
    def count(self):
        """ndarray of int64, shape (n_features,): non-NaN values seen per column."""
        return np.array([], dtype=np.int64) if self._count is None else self._count.copy()

    @property
    def mean(self):
        """ndarray, shape (n_features,): running mean; NaN for empty columns."""
        return self._per_column(self._mean, 1)

    @property
    def variance(self):
        """ndarray, shape (n_features,): ``M2 / (count - ddof)``; NaN if count <= ddof."""
        if self.n_features_ is None:
            return np.array([])
        denom = self._count - self.ddof
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(denom > 0, self._m2 / np.maximum(denom, 1), np.nan)

    @property
    def std(self):
        """ndarray, shape (n_features,): square root of ``variance``."""
        return np.sqrt(self.variance)

    @property
    def minimum(self):
        """ndarray, shape (n_features,): smallest value seen; NaN for empty columns."""
        return self._per_column(self._min, 1)

    @property
    def maximum(self):
        """ndarray, shape (n_features,): largest value seen; NaN for empty columns."""
        return self._per_column(self._max, 1)

    def __repr__(self):
        return f"StreamingStats(n_features={self.n_features_}, n_chunks={self.n_chunks_})"


def update_stats(X_chunk, state=None, ddof=0):
    """Functional form: update (or create) a StreamingStats with one chunk.

    Parameters
    ----------
    X_chunk : array_like, shape (n_samples, n_features) or (n_samples,)
        New rows.
    state : StreamingStats, optional
        Existing summary to update in place. A new one is created if None.
    ddof : int, default 0
        Used only when a new summary is created.

    Returns
    -------
    state : StreamingStats
        The updated summary.

    Raises
    ------
    TypeError
        If ``state`` is given but is not a StreamingStats.

    Complexity
    ----------
    Same as :meth:`StreamingStats.update`.

    Examples
    --------
    >>> state = None
    >>> for chunk in ([1.0, 2.0], [3.0], [4.0, 5.0]):
    ...     state = update_stats(chunk, state)
    >>> float(state.mean[0])
    3.0
    """
    if state is None:
        state = StreamingStats(ddof=ddof)
    elif not isinstance(state, StreamingStats):
        raise TypeError(f"state must be a StreamingStats; got {type(state).__name__}")
    return state.update(X_chunk)

class StreamingHistogram:
    """Fixed-bin histogram of a 1-D stream, with optional sliding window.

    Bin edges are fixed when the histogram is created, so chunks can be
    counted independently and simply added up. Values outside the edges are
    counted separately as ``underflow`` / ``overflow`` rather than dropped
    silently. NaNs are ignored.

    Parameters
    ----------
    bins : int or array_like, default 10
        Number of equal-width bins over ``range``, or explicit strictly
        increasing edges of shape (n_bins + 1,).
    range : tuple of (float, float), optional
        ``(low, high)`` for integer ``bins``. Required when ``bins`` is an int.
    window : int, optional
        If given, only the most recent ``window`` chunks are counted (older
        chunks drop out automatically). None counts the whole stream.

    Attributes
    ----------
    edges : ndarray, shape (n_bins + 1,)
        Bin edges. Bin i covers ``[edges[i], edges[i+1])``; the last bin also
        includes its right edge.

    Raises
    ------
    ValueError
        If ``bins``/``range`` are invalid or ``window`` is not a positive int.

    Complexity
    ----------
    ``update`` is O(n log b) for n values and b bins (binary search per value);
    memory is O(b) without a window and O(window * b) with one.

    Examples
    --------
    >>> h = StreamingHistogram(bins=4, range=(0, 4))
    >>> _ = h.update([0.5, 1.5, 1.5, 3.9])
    >>> h.counts
    array([1, 2, 0, 1])
    >>> float(h.quantile(0.5))
    1.5
    """

    def __init__(self, bins=10, range=None, window=None):
        if isinstance(bins, (int, np.integer)) and not isinstance(bins, bool):
            if bins < 1:
                raise ValueError(f"bins must be at least 1; got {bins}")
            if range is None:
                raise ValueError("range=(low, high) is required when bins is an integer")
            low, high = (float(v) for v in range)
            if not (np.isfinite(low) and np.isfinite(high) and low < high):
                raise ValueError(f"range must be finite with low < high; got {range}")
            edges = np.linspace(low, high, int(bins) + 1)
        else:
            edges = check_array(bins, dtype=np.float64, allow_nan=False, allow_inf=False)
            if edges.ndim != 1 or edges.shape[0] < 2 or np.any(np.diff(edges) <= 0):
                raise ValueError("explicit bins must be a 1-D strictly increasing array of edges")
        if window is not None and (
            isinstance(window, bool) or not isinstance(window, (int, np.integer)) or window < 1
        ):
            raise ValueError(f"window must be a positive integer or None; got {window!r}")
        self.edges = edges
        self.window = None if window is None else int(window)
        self.reset()

    def reset(self):
        """Clear all counts and return self."""
        n_bins = self.edges.shape[0] - 1
        self._total = np.zeros(n_bins + 2, dtype=np.int64)  # [underflow, bins..., overflow]
        self._recent = deque()
        self.n_chunks_ = 0
        return self

    def _count_chunk(self, values):
        """Counts for one chunk as [underflow, bin_0, ..., bin_{b-1}, overflow]."""
        n_bins = self.edges.shape[0] - 1
        # side="right" puts x == edges[i] into bin i; the top edge belongs to the last bin.
        idx = np.searchsorted(self.edges, values, side="right")
        idx[values == self.edges[-1]] = n_bins
        return np.bincount(idx, minlength=n_bins + 2)

    def update(self, x_chunk):
        """Add one chunk of values.

        Parameters
        ----------
        x_chunk : array_like
            Values of any shape; they are flattened. NaNs are ignored and
            infinities are rejected.

        Returns
        -------
        self : StreamingHistogram

        Raises
        ------
        TypeError
            If the chunk is not real numeric.
        ValueError
            If the chunk contains infinity.
        """
        values = check_array(x_chunk, dtype=np.float64, allow_inf=False).ravel()
        values = values[~np.isnan(values)]
        chunk_counts = self._count_chunk(values)
        self._total += chunk_counts
        self.n_chunks_ += 1
        if self.window is not None:
            self._recent.append(chunk_counts)
            if len(self._recent) > self.window:
                self._total -= self._recent.popleft()
        return self

    @property
    def counts(self):
        """ndarray of int64, shape (n_bins,): in-range counts in the current window."""
        return self._total[1:-1].copy()

    @property
    def underflow(self):
        """int: values below ``edges[0]`` in the current window."""
        return int(self._total[0])

    @property
    def overflow(self):
        """int: values above ``edges[-1]`` in the current window."""
        return int(self._total[-1])

    @property
    def total(self):
        """int: in-range values counted in the current window."""
        return int(self._total[1:-1].sum())

    def quantile(self, q):
        """Approximate quantile(s) of the in-range values.

        The bin holding the target rank is found from the cumulative counts,
        then the value is linearly interpolated inside that bin, assuming its
        values are spread evenly. The error is at most one bin width.

        Parameters
        ----------
        q : float or array_like
            Probabilities in [0, 1].

        Returns
        -------
        values : float64 scalar or ndarray, same shape as q
            NaN if no in-range values have been counted.

        Raises
        ------
        ValueError
            If any q is NaN or outside [0, 1].

        Complexity
        ----------
        O(b + m log b) for b bins and m probabilities.
        """
        q_arr = check_array(np.atleast_1d(q), dtype=np.float64, allow_nan=False)
        if np.any((q_arr < 0) | (q_arr > 1)):
            raise ValueError("q must be within [0, 1]")
        counts = self._total[1:-1].astype(np.float64)
        total = counts.sum()
        if total == 0:
            out = np.full(q_arr.shape, np.nan)
        else:
            cdf = np.cumsum(counts)
            target = q_arr * total
            idx = np.searchsorted(cdf, target, side="left")
            idx = np.where(target == 0, np.flatnonzero(counts)[0], idx)
            idx = np.minimum(idx, counts.shape[0] - 1)
            before = cdf[idx] - counts[idx]
            frac = np.clip((target - before) / counts[idx], 0.0, 1.0)
            left, width = self.edges[idx], np.diff(self.edges)[idx]
            out = left + frac * width
        return out.reshape(np.shape(q)) if np.ndim(q) else out[0]

    def __repr__(self):
        return (
            f"StreamingHistogram(n_bins={self.edges.shape[0] - 1}, window={self.window}, "
            f"total={self.total})"
        )