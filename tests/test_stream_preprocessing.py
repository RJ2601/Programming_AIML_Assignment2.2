"""Tests for numcompute_stream.preprocessing."""
 
import numpy as np
import pytest
 
from numcompute import preprocessing as batch
from numcompute.pipeline import NotFittedError
from numcompute_stream.preprocessing import MinMaxScaler, StandardScaler
 
 
def _chunks(X, n):
    return np.array_split(X, n)
 
 
#  StandardScaler
 
 
def test_standard_scaler_partial_fit_matches_batch_fit():
    X = np.random.default_rng(42).normal(3.0, 5.0, size=(600, 4))
    stream = StandardScaler()
    for chunk in _chunks(X, 6):
        stream.partial_fit(chunk)
    ref = batch.StandardScaler().fit(X)
    np.testing.assert_allclose(stream.mean_, ref.mean_)
    np.testing.assert_allclose(stream.scale_, ref.scale_)
    np.testing.assert_allclose(stream.transform(X), ref.transform(X), atol=1e-12)
    np.testing.assert_array_equal(stream.n_samples_seen_, [600] * 4)
 
 
def test_standard_scaler_ready_after_every_chunk():
    X = np.random.default_rng(42).random((90, 2))
    scaler = StandardScaler()
    for i, chunk in enumerate(_chunks(X, 3), start=1):
        scaler.partial_fit(chunk)
        seen = X[: 30 * i]
        np.testing.assert_allclose(scaler.mean_, seen.mean(axis=0))
 
 
def test_standard_scaler_zero_variance_and_nan_columns():
    scaler = StandardScaler()
    scaler.partial_fit([[5.0, np.nan], [5.0, np.nan]]).partial_fit([[5.0, np.nan]])
    np.testing.assert_array_equal(scaler.scale_, [1.0, 1.0])  # no divide-by-zero
    np.testing.assert_array_equal(scaler.transform([[5.0, 2.0]]), [[0.0, 2.0]])
    out = scaler.transform([[np.nan, 1.0]])
    assert np.isnan(out[0, 0])  # NaN stays NaN
 
 
def test_standard_scaler_fit_resets_previous_chunks():
    scaler = StandardScaler().partial_fit([[100.0], [200.0]])
    scaler.fit([[1.0], [3.0]])
    np.testing.assert_allclose(scaler.mean_, [2.0])
    np.testing.assert_array_equal(scaler.n_samples_seen_, [2])
 
 
def test_standard_scaler_errors_and_empty_chunk():
    scaler = StandardScaler().partial_fit(np.empty((0, 2)))
    with pytest.raises(NotFittedError):
        scaler.transform([[1.0, 2.0]])
    scaler.partial_fit([[1.0, 2.0]])
    with pytest.raises(ValueError, match="expected 2"):
        scaler.partial_fit([[1.0, 2.0, 3.0]])
    with pytest.raises(ValueError, match="2 dimensions"):
        scaler.partial_fit([1.0, 2.0])
    with pytest.raises(ValueError, match="at least one sample"):
        StandardScaler().fit(np.empty((0, 2)))
 
 
#  MinMaxScaler
 
 
def test_minmax_partial_fit_matches_batch_fit():
    X = np.random.default_rng(42).uniform(-10, 10, size=(500, 3))
    stream = MinMaxScaler(feature_range=(-1, 1))
    for chunk in _chunks(X, 5):
        stream.partial_fit(chunk)
    ref = batch.MinMaxScaler(feature_range=(-1, 1)).fit(X)
    np.testing.assert_allclose(stream.data_min_, ref.data_min_)
    np.testing.assert_allclose(stream.data_max_, ref.data_max_)
    np.testing.assert_allclose(stream.transform(X), ref.transform(X))
 
 
def test_minmax_range_widens_and_clip_handles_new_extremes():
    mm = MinMaxScaler(clip=True).partial_fit([[2.0], [4.0]])
    np.testing.assert_array_equal(mm.transform([[10.0]]), [[1.0]])  # clipped until seen
    mm.partial_fit([[10.0]])
    np.testing.assert_allclose(mm.transform([[10.0], [6.0]]), [[1.0], [0.5]])
 
 
def test_minmax_constant_chunk_and_bad_range():
    mm = MinMaxScaler().partial_fit([[3.0], [3.0]])
    np.testing.assert_array_equal(mm.transform([[3.0]]), [[0.0]])  # lower bound, no 0/0
    with pytest.raises(ValueError, match="feature_range"):
        MinMaxScaler(feature_range=(1, 0)).partial_fit([[1.0]])
 


