"""Tests for numcompute_stream.stats (streaming statistics)."""

import numpy as np
import pytest

from numcompute_stream.stats import StreamingHistogram, StreamingStats, update_stats


def _stream(X, sizes):
    """Feed X to a StreamingStats in chunks of the given sizes."""
    s, start = StreamingStats(), 0
    for size in sizes:
        s.update(X[start : start + size])
        start += size
    return s


def test_chunked_result_equals_full_batch():
    X = np.random.default_rng(42).normal(5.0, 2.0, size=(1000, 3))
    s = _stream(X, [1, 99, 400, 500])
    np.testing.assert_allclose(s.mean, X.mean(axis=0))
    np.testing.assert_allclose(s.variance, X.var(axis=0))
    np.testing.assert_allclose(s.minimum, X.min(axis=0))
    np.testing.assert_allclose(s.maximum, X.max(axis=0))
    np.testing.assert_array_equal(s.count, [1000, 1000, 1000])


def test_result_does_not_depend_on_chunk_sizes():
    X = np.random.default_rng(42).random((300, 2))
    a = _stream(X, [300])
    b = _stream(X, [7] * 42 + [6])
    np.testing.assert_allclose(a.mean, b.mean)
    np.testing.assert_allclose(a.variance, b.variance)


def test_nans_are_ignored_per_column():
    X = np.array([[1.0, np.nan], [3.0, 4.0], [np.nan, 6.0]])
    s = StreamingStats().update(X[:2]).update(X[2:])
    np.testing.assert_array_equal(s.count, [2, 2])
    np.testing.assert_allclose(s.mean, [2.0, 5.0])
    np.testing.assert_allclose(s.variance, [1.0, 1.0])


def test_all_nan_chunk_leaves_column_unchanged():
    s = StreamingStats().update([[1.0], [3.0]])
    s.update([[np.nan], [np.nan]])
    np.testing.assert_array_equal(s.count, [2])
    np.testing.assert_allclose(s.mean, [2.0])
    np.testing.assert_allclose(s.minimum, [1.0])


def test_zero_variance_chunks():
    s = StreamingStats().update(np.full((50, 2), 7.0)).update(np.full((20, 2), 7.0))
    np.testing.assert_array_equal(s.variance, [0.0, 0.0])
    np.testing.assert_array_equal(s.std, [0.0, 0.0])


def test_large_offset_is_numerically_stable():
    # sum(x^2) - n*mean^2 would lose all precision here; Welford/Chan does not.
    X = 1e9 + np.random.default_rng(42).normal(0, 1, size=(10_000, 1))
    s = _stream(X, [1000] * 10)
    np.testing.assert_allclose(s.variance, X.var(axis=0), rtol=1e-6)


def test_ddof_and_too_few_samples():
    s = StreamingStats(ddof=1).update([1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(s.variance, [np.var([1, 2, 3, 4], ddof=1)])
    single = StreamingStats(ddof=1).update([5.0])
    assert np.isnan(single.variance[0])


def test_empty_state_and_empty_chunk():
    s = StreamingStats()
    assert s.mean.size == 0 and s.count.size == 0
    s.update(np.empty((0, 3)))
    assert s.n_features_ is None and s.n_chunks_ == 1
    s.update([[1.0, 2.0, 3.0]]).update(np.empty((0, 3)))
    np.testing.assert_array_equal(s.count, [1, 1, 1])


def test_merge_equals_single_stream_and_leaves_other_unchanged():
    X = np.random.default_rng(42).random((200, 2))
    a = StreamingStats().update(X[:120])
    b = StreamingStats().update(X[120:])
    b_mean = b.mean.copy()
    a.merge(b)
    np.testing.assert_allclose(a.mean, X.mean(axis=0))
    np.testing.assert_allclose(a.variance, X.var(axis=0))
    np.testing.assert_allclose(b.mean, b_mean)


def test_update_stats_function_and_alias():
    state = None
    for chunk in ([1.0, 2.0], [3.0], [4.0, 5.0]):
        state = update_stats(chunk, state)
    np.testing.assert_allclose(state.mean, [3.0])
    alias = StreamingStats().update_stats([1.0, 5.0])
    np.testing.assert_allclose(alias.mean, [3.0])


def test_reset_and_noncontiguous_input():
    X = np.arange(20.0).reshape(10, 2)
    s = StreamingStats().update(X[::2]).reset()
    assert s.n_features_ is None
    s.update(X.T.T[::3])
    np.testing.assert_allclose(s.mean, X[::3].mean(axis=0))


def test_errors():
    s = StreamingStats().update([[1.0, 2.0]])
    with pytest.raises(ValueError, match="expected 2"):
        s.update([[1.0, 2.0, 3.0]])
    with pytest.raises(ValueError, match="infinite"):
        s.update([[np.inf, 1.0]])
    with pytest.raises(TypeError, match="real numeric"):
        s.update([["a", "b"]])
    with pytest.raises(ValueError, match="1-D or 2-D"):
        s.update(np.zeros((2, 2, 2)))
    with pytest.raises(ValueError, match="ddof"):
        StreamingStats(ddof=-1)
    with pytest.raises(TypeError, match="StreamingStats"):
        update_stats([1.0], state="nope")
    with pytest.raises(ValueError, match="cannot merge"):
        s.merge(StreamingStats().update([1.0]))


#  StreamingHistogram


def test_histogram_chunks_match_numpy_histogram():
    x = np.random.default_rng(42).uniform(0, 10, size=5000)
    h = StreamingHistogram(bins=20, range=(0, 10))
    for chunk in np.array_split(x, 7):
        h.update(chunk)
    expected, _ = np.histogram(x, bins=20, range=(0, 10))
    np.testing.assert_array_equal(h.counts, expected)
    assert h.total == 5000 and h.underflow == 0 and h.overflow == 0


def test_histogram_edges_nans_and_out_of_range():
    h = StreamingHistogram(bins=[0.0, 1.0, 2.0])
    h.update([0.0, 1.0, 2.0, np.nan, -5.0, 9.0])
    np.testing.assert_array_equal(h.counts, [1, 2])  # top edge 2.0 is in the last bin
    assert h.underflow == 1 and h.overflow == 1


def test_sliding_window_keeps_only_recent_chunks():
    h = StreamingHistogram(bins=2, range=(0, 2), window=2)
    h.update([0.5]).update([1.5, 1.5]).update([1.5])
    np.testing.assert_array_equal(h.counts, [0, 3])  # the first chunk dropped out
    assert h.n_chunks_ == 3


def test_histogram_quantiles_close_to_exact():
    x = np.random.default_rng(42).normal(50, 10, size=20_000)
    h = StreamingHistogram(bins=200, range=(0, 100))
    for chunk in np.array_split(x, 10):
        h.update(chunk)
    q = [0.1, 0.25, 0.5, 0.75, 0.9]
    bin_width = 100 / 200
    np.testing.assert_allclose(h.quantile(q), np.quantile(x, q), atol=bin_width)


def test_quantile_extremes_and_empty():
    h = StreamingHistogram(bins=4, range=(0, 4))
    assert np.isnan(h.quantile(0.5))
    h.update([1.2, 1.7, 2.5])
    assert h.quantile(0.0) == 1.0  # lower edge of the first non-empty bin
    assert h.quantile(1.0) == 3.0  # upper edge of the last non-empty bin
    assert h.quantile([0.5]).shape == (1,)


def test_histogram_errors():
    with pytest.raises(ValueError, match="range"):
        StreamingHistogram(bins=5)
    with pytest.raises(ValueError, match="strictly increasing"):
        StreamingHistogram(bins=[0, 2, 1])
    with pytest.raises(ValueError, match="window"):
        StreamingHistogram(bins=3, range=(0, 1), window=0)
    with pytest.raises(ValueError, match="within"):
        StreamingHistogram(bins=3, range=(0, 1)).quantile(1.5)