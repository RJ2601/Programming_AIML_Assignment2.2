"""Tests for numcompute_stream.metrics (streaming metrics)."""

import numpy as np
import pytest

from numcompute import metrics as batch
from numcompute_stream.metrics import (
    RollingMetric,
    StreamingAccuracy,
    StreamingAUC,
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


# ---------------------------------------------------------------- StreamingAUC


def test_streaming_auc_equals_batch_roc_auc_with_ties():
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, size=600)
    score = np.round(np.clip(0.3 * y + rng.random(600) * 0.7, 0, 1), 2)  # many ties
    auc = StreamingAUC()
    for t, s in zip(np.array_split(y, 6), np.array_split(score, 6)):
        auc.update(t, s)
    fpr, tpr, _ = batch.roc_curve(y, score)
    assert auc.result() == pytest.approx(batch.auc(fpr, tpr))
    s_fpr, s_tpr, _ = auc.roc_curve()
    np.testing.assert_allclose(s_fpr, fpr)
    np.testing.assert_allclose(s_tpr, tpr)
    assert auc.n_positive_ + auc.n_negative_ == 600


def test_streaming_auc_one_class_so_far_and_string_labels():
    auc = StreamingAUC(pos_label="yes").update(["yes", "yes"], [0.9, 0.2])
    with pytest.warns(UndefinedMetricWarning, match="no negative"):
        assert np.isnan(auc.result())
    auc.update(["no"], [0.1])
    assert auc.result() == 1.0


def test_streaming_auc_decimals_bounds_memory_and_errors():
    auc = StreamingAUC(decimals=1).update([0, 1, 0, 1], [0.11, 0.12, 0.13, 0.91])
    assert auc._scores.shape[0] == 2  # 0.11, 0.12, 0.13 all round to 0.1
    with pytest.raises(ValueError, match="binary"):
        StreamingAUC().update([0, 1, 2], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="NaN"):
        StreamingAUC().update([0, 1], [0.1, np.nan])
    with pytest.raises(ValueError, match="no samples"):
        StreamingAUC().result()


#  RollingMetric


def test_rolling_metric_forgets_old_chunks():
    rolling = RollingMetric(StreamingAccuracy, window=2)
    cumulative = StreamingAccuracy()
    for t, p in [([1, 1], [1, 1]), ([1, 1], [0, 0]), ([1, 1], [0, 0])]:
        rolling.update(t, p)
        cumulative.update(t, p)
    assert rolling.result() == 0.0  # only the last two (wrong) chunks
    assert cumulative.result() == pytest.approx(1 / 3)
    assert rolling.n_chunks_ == 2


def test_rolling_metric_with_kwargs_auc_and_errors():
    rolling = RollingMetric(StreamingF1, window=3, average="macro")
    rolling.update([0, 1, 2], [0, 1, 2])
    assert rolling.result() == 1.0
    rolling_auc = RollingMetric(StreamingAUC, window=1).update([0, 1], [0.2, 0.8])
    assert rolling_auc.result() == 1.0
    with pytest.raises(ValueError, match="window"):
        RollingMetric(StreamingAccuracy, window=0)
    with pytest.raises(TypeError, match="callable"):
        RollingMetric("accuracy", window=2)
    with pytest.raises(ValueError, match="no chunks"):
        RollingMetric(StreamingAccuracy, window=2).result()