"""Tests for numcompute_stream.stream (StreamTrainer)."""

import numpy as np
import pytest

from numcompute.metrics import accuracy
from numcompute_stream.metrics import StreamingF1
from numcompute_stream.pipeline import Pipeline
from numcompute_stream.preprocessing import StandardScaler
from numcompute_stream.stream import StreamTrainer, memory_footprint
from numcompute_stream.tree import DecisionTreeClassifier


def _stream(n=600, n_chunks=6, seed=42):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n)
    X = rng.normal(size=(n, 3)) + np.c_[y * 2.5, np.zeros(n), np.zeros(n)]
    return list(zip(np.array_split(X, n_chunks), np.array_split(y, n_chunks)))


def test_test_then_train_log_and_cumulative_accuracy():
    chunks = _stream()
    trainer = StreamTrainer(DecisionTreeClassifier(max_depth=3, buffer_size=100))
    log = trainer.run(chunks)
    assert len(log) == 6
    assert log[0]["scored"] is False and np.isnan(log[0]["chunk_accuracy"])  # nothing trained yet
    assert all(row["scored"] for row in log[1:])
    # cumulative accuracy = accuracy over every scored chunk so far
    tree = DecisionTreeClassifier(max_depth=3)
    preds, truth = [], []
    for i, (X, y) in enumerate(chunks):
        if i > 0:
            preds.append(tree.predict(X))
            truth.append(y)
        tree.fit(X, y)  # buffer_size=100 == chunk size, so every chunk retrains
    assert log[-1]["cumulative_accuracy"] == pytest.approx(
        accuracy(np.concatenate(truth), np.concatenate(preds))
    )


def test_retrain_flags_follow_buffer_size():
    trainer = StreamTrainer(DecisionTreeClassifier(max_depth=3, buffer_size=250))
    log = trainer.run(_stream())  # 100 rows per chunk: 300 >= 250 at chunks 2 and 5
    assert [row["retrained"] for row in log] == [False, False, True, False, False, True]
    assert log[-1]["n_retrains"] == 2


def test_memory_and_timing_are_logged():
    log = StreamTrainer(DecisionTreeClassifier(buffer_size=100)).run(_stream())
    assert all(row["memory_bytes"] > 0 for row in log)
    assert all(row["fit_seconds"] >= 0 and row["score_seconds"] >= 0 for row in log)
    assert memory_footprint({"a": np.zeros(4), "b": [np.zeros(2)]}) == 48


def test_pipeline_rolling_window_custom_metrics_and_history():
    pipe = Pipeline([("scale", StandardScaler()),
                     ("model", DecisionTreeClassifier(max_depth=3, buffer_size=100))])
    trainer = StreamTrainer(
        pipe, metrics={"f1": lambda: StreamingF1(average="macro")}, window=2
    )
    trainer.run(_stream())
    hist = trainer.history
    assert {"chunk_f1", "cumulative_f1", "rolling_f1", "memory_bytes"} <= set(hist)
    assert hist["chunk"].tolist() == list(range(6))
    assert trainer.last_y_pred_.shape == trainer.last_y_true_.shape == (100,)


def test_score_and_fit_chunk_directly_and_errors():
    X, y = _stream()[0]
    trainer = StreamTrainer(DecisionTreeClassifier(buffer_size=10))
    assert trainer.score_chunk(X, y) is None  # untrained model: nothing to score
    assert trainer.fit_chunk(X, y)["retrained"] is True
    scores = trainer.score_chunk(X, y)
    assert scores["chunk_accuracy"] == 1.0  # unlimited depth fits the chunk it saw
    with pytest.raises(TypeError, match="partial_fit"):
        StreamTrainer(object())
    with pytest.raises(TypeError, match="callable"):
        StreamTrainer(DecisionTreeClassifier(), metrics={"acc": 3})