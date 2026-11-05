"""Tests for numcompute_stream.metrics (streaming metrics)."""

import numpy as np
import pytest

from numcompute import metrics as batch
from numcompute_stream.metrics import (
    StreamingAccuracy,
    StreamingConfusionMatrix,
    StreamingF1,
    StreamingPrecision,
    StreamingRecall,
    UndefinedMetricWarning,
)


def _feed(metric, y_true, y_pred, n_chunks):
    for t, p in zip(np.array_split(y_true, n_chunks), np.array_split(y_pred, n_chunks)):
        metric.update(t, p)
    return metric


def _labels(n=400, k=3, seed=42):
    rng = np.random.default_rng(seed)
    y_true = rng.integers(0, k, size=n)
    y_pred = np.where(rng.random(n) < 0.7, y_true, rng.integers(0, k, size=n))
    return y_true, y_pred


def test_confusion_matrix_over_chunks_equals_batch():
    y_true, y_pred = _labels()
    cm = _feed(StreamingConfusionMatrix(), y_true, y_pred, 7)
    np.testing.assert_array_equal(cm.result(), batch.confusion_matrix(y_true, y_pred))
    assert cm.n_samples_ == 400 and cm.n_chunks_ == 7


def test_classes_appearing_in_later_chunks_grow_the_matrix():
    cm = StreamingConfusionMatrix().update([0, 0], [0, 0])
    np.testing.assert_array_equal(cm.result(), [[2]])
    cm.update([2, 1], [2, 0])  # classes 1 and 2 are new
    np.testing.assert_array_equal(cm.classes_, [0, 1, 2])
    np.testing.assert_array_equal(cm.result(), [[2, 0, 0], [1, 0, 0], [0, 0, 1]])


def test_string_labels_and_empty_chunk():
    acc = StreamingAccuracy().update(["yes", "no"], ["yes", "yes"])
    acc.update([], [])  # no-op
    acc.update(["no"], ["no"])
    assert acc.result() == pytest.approx(2 / 3)
    assert acc.n_chunks_ == 2


@pytest.mark.parametrize("average", ["binary", "macro", "micro"])
def test_prf_streaming_equals_batch(average):
    k = 2 if average == "binary" else 3
    y_true, y_pred = _labels(k=k)
    for stream_cls, batch_fn in [
        (StreamingPrecision, batch.precision),
        (StreamingRecall, batch.recall),
        (StreamingF1, batch.f1),
    ]:
        metric = _feed(stream_cls(average=average), y_true, y_pred, 5)
        assert metric.result() == pytest.approx(batch_fn(y_true, y_pred, average=average))
    acc = _feed(StreamingAccuracy(), y_true, y_pred, 5)
    assert acc.result() == pytest.approx(batch.accuracy(y_true, y_pred))


def test_result_tracks_each_chunk_and_reset():
    acc = StreamingAccuracy()
    acc.update([1, 1], [1, 1])
    assert acc.result() == 1.0
    acc.update([1, 1], [0, 0])
    assert acc.result() == 0.5  # cumulative, not just the last chunk
    acc.reset()
    with pytest.raises(ValueError, match="no samples"):
        acc.result()


def test_zero_division_and_unseen_positive_class():
    p = StreamingPrecision().update([1, 0], [0, 0])
    with pytest.warns(UndefinedMetricWarning, match="precision"):
        assert p.result() == 0.0  # nothing predicted positive
    r = StreamingRecall().update([0, 0], [0, 0])  # class 1 not seen yet
    with pytest.warns(UndefinedMetricWarning, match="recall"):
        assert r.result() == 0.0


def test_metric_errors():
    with pytest.raises(ValueError, match="average must be one of"):
        StreamingF1(average="weighted")
    with pytest.raises(ValueError, match="got 2 and 3"):
        StreamingAccuracy().update([0, 1], [0, 1, 1])
    with pytest.raises(ValueError, match="at most 2 classes"):
        StreamingRecall().update([0, 1, 2], [0, 1, 2]).result()
    with pytest.raises(TypeError, match="do not match"):
        StreamingAccuracy().update([0, 1], [0, 1]).update(["a"], ["a"])
    with pytest.raises(ValueError, match="pos_label"):
        StreamingF1().update(["a", "b"], ["a", "b"]).result()