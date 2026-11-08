"""Tests for numcompute_stream.pipeline (partial_fit pipelines)."""

import numpy as np
import pytest

from numcompute.pipeline import NotFittedError
from numcompute.preprocessing import StandardScaler as BatchScaler
from numcompute_stream.pipeline import Pipeline
from numcompute_stream.preprocessing import MinMaxScaler, SimpleImputer, StandardScaler
from numcompute_stream.tree import DecisionTreeClassifier


def _data(n=400, seed=42):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n)
    X = rng.normal(size=(n, 3)) * [1.0, 10.0, 100.0] + np.c_[y * 2.0, np.zeros(n), np.zeros(n)]
    return X, y


def test_spec_example_trains_chunk_by_chunk():
    X, y = _data()
    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("model", DecisionTreeClassifier(max_depth=5, buffer_size=100)),
    ])
    for X_chunk, y_chunk in zip(np.array_split(X, 8), np.array_split(y, 8)):
        pipe.partial_fit(X_chunk, y_chunk)
    assert pipe["model"].n_retrains_ == 4  # 400 samples / buffer of 100
    assert np.mean(pipe.predict(X) == y) > 0.8
    proba = pipe.predict_proba(X[:5])
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_partial_fit_equals_manual_chaining():
    X, y = _data()
    pipe = Pipeline([("impute", SimpleImputer()), ("scale", StandardScaler())])
    imp, scale = SimpleImputer(), StandardScaler()
    X = X.copy()
    X[::9, 1] = np.nan
    for chunk in np.array_split(X, 4):
        pipe.partial_fit(chunk)
        scale.partial_fit(imp.partial_fit(chunk).transform(chunk))
    np.testing.assert_allclose(pipe.transform(X), scale.transform(imp.transform(X)))


def test_streamed_scaler_matches_batch_scaler_inside_pipeline():
    X, _ = _data()
    pipe = Pipeline([("scale", StandardScaler()), ("minmax", MinMaxScaler())])
    for chunk in np.array_split(X, 5):
        pipe.partial_fit(chunk)
    np.testing.assert_allclose(pipe["scale"].mean_, BatchScaler().fit(X).mean_)
    assert isinstance(pipe[:1], Pipeline) and len(pipe[:1]) == 1


def test_pipeline_errors():
    X, y = _data()
    pipe = Pipeline([("scale", BatchScaler()), ("model", DecisionTreeClassifier())])
    with pytest.raises(TypeError, match="do not support partial_fit"):
        pipe.partial_fit(X, y)
    fresh = Pipeline([("scale", StandardScaler()), ("model", DecisionTreeClassifier())])
    with pytest.raises(NotFittedError):
        fresh.predict(X)
    no_proba = Pipeline([("scale", StandardScaler()), ("mm", MinMaxScaler())])
    with pytest.raises(TypeError, match="predict_proba"):
        no_proba.predict_proba(X)


def test_buffer_is_transformed_with_latest_statistics_at_retrain():
    X, y = _data()
    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("model", DecisionTreeClassifier(max_depth=3, buffer_size=200)),
    ])
    for X_chunk, y_chunk in zip(np.array_split(X[:200], 4), np.array_split(y[:200], 4)):
        pipe.partial_fit(X_chunk, y_chunk)
    # The retrain must equal a tree fit on the whole buffer scaled with the final statistics.
    scaled = pipe["scale"].transform(X[:200])
    ref = DecisionTreeClassifier(max_depth=3).fit(scaled, y[:200])
    np.testing.assert_array_equal(pipe["model"].threshold_, ref.threshold_)
    assert pipe.buffer_count_ == 0 and pipe["model"].n_retrains_ == 1


def test_flush_trains_on_partial_buffer():
    X, y = _data()
    model = DecisionTreeClassifier(buffer_size=1000)
    pipe = Pipeline([("scale", StandardScaler()), ("model", model)])
    pipe.partial_fit(X[:300], y[:300])
    assert pipe.buffer_count_ == 300 and not hasattr(pipe["model"], "feature_")
    pipe.flush()
    assert pipe["model"].n_retrains_ == 1 and pipe.buffer_count_ == 0