"""Streaming classification metrics with update(), reset() and result().

Every metric follows the same three-method protocol:

    metric.update(y_true_chunk, y_pred_chunk)   # add one chunk, returns self
    metric.result()                             # value over everything seen so far
    metric.reset()                              # start again

The classification metrics all accumulate one confusion matrix, which is
enough to compute accuracy, precision, recall and F1 exactly at any point:
summing per-chunk confusion matrices gives the confusion matrix of the whole
stream, so the streaming result equals the batch result on all data.

Each chunk is counted with the vectorised ``numcompute.metrics.confusion_matrix``
(one ``np.bincount``). Labels may be numbers, booleans or strings; classes
that first appear in a later chunk are added to the matrix automatically.
"""

import warnings
from collections import deque

import numpy as np

from numcompute import metrics as _batch
from numcompute.metrics import UndefinedMetricWarning, _check_label_pair, _safe_divide
from numcompute.utils import check_array, check_labels, check_same_length

__all__ = [
    "UndefinedMetricWarning",
    "StreamingConfusionMatrix",
    "StreamingAccuracy",
    "StreamingPrecision",
    "StreamingRecall",
    "StreamingF1",
        "StreamingF1",
    "StreamingAUC",
    "RollingMetric",
]

_AVERAGES = ("binary", "macro", "micro")

def _label_union(*arrays):
    """Sorted distinct labels of several arrays.

    For small non-negative integer labels a presence count with np.bincount is
    O(n); everything else (strings, floats, large ints) uses np.union1d, which
    sorts.
    """
    both = np.concatenate(arrays)
    if both.dtype.kind in "iu" and both.size and both.min() >= 0 and both.max() <= 4 * both.size:
        return np.flatnonzero(np.bincount(both)).astype(both.dtype)
    return np.unique(both)

class StreamingConfusionMatrix:
    """Confusion matrix accumulated over a stream of chunks.

    Attributes
    ----------
    classes_ : ndarray or None
        Sorted labels seen so far (row/column order of the matrix).
    n_samples_ : int
        Number of samples seen since the last reset.
    n_chunks_ : int
        Number of non-empty chunks seen since the last reset.

    Raises
    ------
    TypeError
        If labels mix numbers and strings, or have unsupported types.
    ValueError
        If a chunk's y_true and y_pred differ in length, contain NaN, or are
        not 1-D; or if ``result`` is called before any samples.

    Complexity
    ----------
    ``update`` is O(n log n + k^2) for an n-sample chunk and k classes;
    memory is O(k^2), independent of the stream length.

    Examples
    --------
    >>> cm = StreamingConfusionMatrix()
    >>> _ = cm.update([0, 1], [0, 1]).update([1, 2], [0, 2])
    >>> cm.classes_
    array([0, 1, 2])
    >>> cm.result()
    array([[1, 0, 0],
           [1, 1, 0],
           [0, 0, 1]])
    """

    def __init__(self):
        self.reset()

    def reset(self):
        """Forget all chunks and return self."""
        self.classes_ = None
        self._matrix = None
        self.n_samples_ = 0
        self.n_chunks_ = 0
        return self

    def _grow(self, classes):
        """Re-index the matrix onto a larger, sorted set of classes."""
        k = classes.shape[0]
        grown = np.zeros((k, k), dtype=np.int64)
        if self.classes_ is not None:
            idx = np.searchsorted(classes, self.classes_)
            grown[np.ix_(idx, idx)] = self._matrix
        self.classes_ = classes
        self._matrix = grown

# Integer labels 0..k-1 are already valid matrix indices (fast path).
        self._dense = classes.dtype.kind in "iu" and np.array_equal(classes, np.arange(k))

    def update(self, y_true, y_pred):
        """Add one chunk of true and predicted labels.

        Parameters
        ----------
        y_true : array_like, shape (n_samples,)
            True labels of the chunk.
        y_pred : array_like, shape (n_samples,)
            Predicted labels of the chunk. An empty chunk is a no-op.

        Returns
        -------
        self
        """
        if np.shape(y_true) == (0,) and np.shape(y_pred) == (0,):
            return self
        y_true, y_pred = _check_label_pair(y_true, y_pred)
        if self.classes_ is None:
            self._grow(_label_union(y_true, y_pred))
        else:
            if (self.classes_.dtype.kind in "USO") != (y_true.dtype.kind in "USO"):
                raise TypeError(
                    f"chunk labels of dtype {y_true.dtype} do not match earlier "
                    f"labels of dtype {self.classes_.dtype}"
                )
            # Sorting labels (np.union1d) is the expensive step, so only do it
            # when the chunk actually contains a class we have not seen before.
            k = self.classes_.shape[0]
            if self._dense and y_true.dtype.kind in "iu" and y_pred.dtype.kind in "iu":
                low = min(y_true.min(), y_pred.min())
                high = max(y_true.max(), y_pred.max())
                has_new = low < 0 or high >= k
            else:
                both = np.concatenate([y_true, y_pred])
                pos = np.clip(np.searchsorted(self.classes_, both), 0, k - 1)
                has_new = bool(np.any(self.classes_[pos] != both))
            if has_new:
                self._grow(_label_union(self.classes_, y_true, y_pred))
        k = self.classes_.shape[0]
        if self._dense and y_true.dtype.kind in "iu" and y_pred.dtype.kind in "iu":
            t, p = y_true, y_pred
        else:
            t, p = np.searchsorted(self.classes_, y_true), np.searchsorted(self.classes_, y_pred)
        self._matrix += np.bincount(t * k + p, minlength=k * k).reshape(k, k)
        self.n_samples_ += y_true.shape[0]
        self.n_chunks_ += 1
        return self

    
    def _require_data(self):
        if self.n_samples_ == 0:
            raise ValueError(f"{type(self).__name__} has no samples yet; call update first")

    def result(self):
        """Return the accumulated confusion matrix.

        Returns
        -------
        cm : ndarray of int64, shape (n_classes, n_classes)
            Rows are true labels, columns predicted labels, both in
            ``classes_`` order.
        """
        self._require_data()
        return self._matrix.copy()

    def __repr__(self):
        return f"{type(self).__name__}(n_samples={self.n_samples_}, n_chunks={self.n_chunks_})"


class StreamingAccuracy(StreamingConfusionMatrix):
    """Running accuracy: correct predictions / samples seen so far.

    Examples
    --------
    >>> acc = StreamingAccuracy()
    >>> _ = acc.update([1, 0], [1, 1]).update([1, 1], [1, 1])
    >>> acc.result()
    0.75
    """

    def result(self):
        """Return accuracy in [0, 1] over all samples seen so far."""
        self._require_data()
        return float(np.trace(self._matrix) / self.n_samples_)


class _StreamingPRF(StreamingConfusionMatrix):
    """Shared code for precision, recall and F1 from the running matrix."""

    _name = "metric"

    def __init__(self, average="binary", pos_label=1):
        if average not in _AVERAGES:
            raise ValueError(f"average must be one of {_AVERAGES}; got {average!r}")
        self.average = average
        self.pos_label = pos_label
        super().__init__()

    def _counts(self):
        """True-positive, false-positive and false-negative counts for ``average``."""
        self._require_data()
        cm = self._matrix
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp  # predicted as the class, but wrong
        fn = cm.sum(axis=1) - tp  # belong to the class, but missed
        if self.average == "binary":
            if self.classes_.shape[0] > 2:
                raise ValueError(
                    f"average='binary' needs at most 2 classes; got {self.classes_.shape[0]}. "
                    "Use average='macro' or 'micro'."
                )
            hit = np.flatnonzero(self.classes_ == self.pos_label)
            if hit.size == 0:
                if self.classes_.shape[0] == 2:
                    raise ValueError(
                        f"pos_label={self.pos_label!r} is not one of the labels {self.classes_}"
                    )
                return np.zeros(1), np.zeros(1), np.zeros(1)  # positive class not seen yet
            i = hit[0]
            return tp[[i]], fp[[i]], fn[[i]]
        if self.average == "micro":
            return np.array([tp.sum()]), np.array([fp.sum()]), np.array([fn.sum()])
        return tp, fp, fn

    def __repr__(self):
        return (
            f"{type(self).__name__}(average={self.average!r}, pos_label={self.pos_label!r}, "
            f"n_samples={self.n_samples_})"
        )


class StreamingPrecision(_StreamingPRF):
    """Running precision ``tp / (tp + fp)``.

    Parameters
    ----------
    average : {'binary', 'macro', 'micro'}, default 'binary'
        As in ``numcompute.metrics.precision``.
    pos_label : label, default 1
        Positive class for ``average='binary'``.

    Returns 0.0 with an ``UndefinedMetricWarning`` when nothing has been
    predicted positive yet.

    Examples
    --------
    >>> p = StreamingPrecision()
    >>> _ = p.update([1, 0], [1, 1]).update([1], [1])
    >>> round(p.result(), 4)
    0.6667
    """

    def result(self):
        """Return precision over all samples seen so far."""
        tp, fp, _ = self._counts()
        return float(np.mean(_safe_divide(tp, tp + fp, "precision")))


class StreamingRecall(_StreamingPRF):
    """Running recall ``tp / (tp + fn)``.

    Parameters
    ----------
    average : {'binary', 'macro', 'micro'}, default 'binary'
    pos_label : label, default 1

    Examples
    --------
    >>> r = StreamingRecall()
    >>> _ = r.update([1, 1], [1, 0]).update([1, 0], [1, 0])
    >>> round(r.result(), 4)
    0.6667
    """

    def result(self):
        """Return recall over all samples seen so far."""
        tp, _, fn = self._counts()
        return float(np.mean(_safe_divide(tp, tp + fn, "recall")))


class StreamingF1(_StreamingPRF):
    """Running F1 score ``2 tp / (2 tp + fp + fn)``.

    Parameters
    ----------
    average : {'binary', 'macro', 'micro'}, default 'binary'
    pos_label : label, default 1

    Examples
    --------
    >>> f = StreamingF1()
    >>> _ = f.update([1, 0, 1], [1, 1, 0])
    >>> f.result()
    0.5
    """

    def result(self):
        """Return F1 over all samples seen so far."""
        tp, fp, fn = self._counts()
        return float(np.mean(_safe_divide(2 * tp, 2 * tp + fp + fn, "f1")))

# ---------------------------------------------------------------------------
# Accumulating ROC AUC
# ---------------------------------------------------------------------------


class StreamingAUC:
    """ROC AUC accumulated over a stream, exact and with tie handling.

    Instead of keeping every score, it keeps one row per distinct score:
    ``(score, number of positives, number of negatives)``. New chunks are
    merged into this table with ``np.unique`` + ``np.bincount``. Sorting the
    table by score (descending) and taking cumulative sums gives the true- and
    false-positive counts at every threshold; tied scores share one row, so
    they form a single threshold, exactly as in ``numcompute.metrics.roc_curve``.

    Parameters
    ----------
    pos_label : label, default 1
        The label treated as positive.
    decimals : int, optional
        Round scores to this many decimals before storing them. This bounds
        memory (at most ``10**decimals + 1`` rows for scores in [0, 1]) at the
        cost of merging near-equal scores. None keeps scores exactly.

    Attributes
    ----------
    n_samples_ : int
    n_positive_, n_negative_ : int

    Raises
    ------
    ValueError
        Mismatched lengths, more than two classes in a chunk, NaN/inf scores,
        or ``result`` before any samples.

    Complexity
    ----------
    ``update``: O((u + n) log(u + n)) for u stored distinct scores and an
    n-sample chunk. Memory O(u). A depth-limited tree only produces a few
    distinct probabilities, so u stays small in practice.

    Examples
    --------
    >>> auc = StreamingAUC()
    >>> _ = auc.update([0, 0], [0.1, 0.4]).update([1, 1], [0.35, 0.8])
    >>> auc.result()
    0.75
    """

    def __init__(self, pos_label=1, decimals=None):
        bad_type = isinstance(decimals, bool) or not isinstance(decimals, (int, np.integer))
        if decimals is not None and (bad_type or decimals < 0):
            raise ValueError(f"decimals must be a non-negative integer or None; got {decimals!r}")
        self.pos_label = pos_label
        self.decimals = decimals
        self.reset()

    def reset(self):
        """Forget all chunks and return self."""
        self._scores = np.empty(0)
        self._pos = np.empty(0, dtype=np.int64)
        self._neg = np.empty(0, dtype=np.int64)
        self.n_samples_ = 0
        return self

    @property
    def n_positive_(self):
        return int(self._pos.sum())

    @property
    def n_negative_(self):
        return int(self._neg.sum())

    def update(self, y_true, y_score):
        """Add one chunk of labels and scores.

        Parameters
        ----------
        y_true : array_like, shape (n_samples,)
            True binary labels.
        y_score : array_like, shape (n_samples,)
            Scores, higher meaning "more likely positive" (e.g. a predicted
            probability of the positive class). An empty chunk is a no-op.

        Returns
        -------
        self : StreamingAUC
        """
        if np.shape(y_true) == (0,) and np.shape(y_score) == (0,):
            return self
        y_true = check_labels(y_true)
        y_score = check_array(y_score, dtype=np.float64, allow_nan=False, allow_inf=False)
        if y_score.ndim != 1:
            raise ValueError(f"y_score must have 1 dimension; got shape {y_score.shape}")
        check_same_length(y_true, y_score)
        if np.unique(y_true).shape[0] > 2:
            raise ValueError("StreamingAUC only supports binary y_true")
        if self.decimals is not None:
            y_score = np.round(y_score, self.decimals)
        positive = (y_true == self.pos_label).astype(np.int64)

        scores = np.concatenate([self._scores, y_score])
        pos = np.concatenate([self._pos, positive])
        neg = np.concatenate([self._neg, 1 - positive])
        merged, inverse = np.unique(scores, return_inverse=True)
        self._scores = merged
        self._pos = np.bincount(inverse, weights=pos, minlength=merged.shape[0]).astype(np.int64)
        self._neg = np.bincount(inverse, weights=neg, minlength=merged.shape[0]).astype(np.int64)
        self.n_samples_ += y_true.shape[0]
        return self

    def roc_curve(self):
        """Return the accumulated ROC curve.

        Returns
        -------
        fpr, tpr : ndarray of float64, shape (n_thresholds + 1,)
            False- and true-positive rates, starting at 0.
        thresholds : ndarray of float64, shape (n_thresholds + 1,)
            Decreasing; the first is ``inf``.

        Warns
        -----
        UndefinedMetricWarning
            If only one class has been seen (the other rate is NaN).
        """
        if self.n_samples_ == 0:
            raise ValueError("StreamingAUC has no samples yet; call update first")
        order = np.argsort(-self._scores, kind="stable")
        tps = np.r_[0, np.cumsum(self._pos[order])].astype(np.float64)
        fps = np.r_[0, np.cumsum(self._neg[order])].astype(np.float64)
        thresholds = np.r_[np.inf, self._scores[order]]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            fpr = fps / fps[-1] if fps[-1] > 0 else np.full_like(fps, np.nan)
            tpr = tps / tps[-1] if tps[-1] > 0 else np.full_like(tps, np.nan)
        if fps[-1] == 0 or tps[-1] == 0:
            missing = "negative" if fps[-1] == 0 else "positive"
            warnings.warn(
                f"no {missing} samples seen yet; ROC is undefined", UndefinedMetricWarning,
                stacklevel=2,
            )
        return fpr, tpr, thresholds

    def result(self):
        """Return the area under the accumulated ROC curve (NaN if one class only)."""
        fpr, tpr, _ = self.roc_curve()
        if np.isnan(fpr).any() or np.isnan(tpr).any():
            return float("nan")
        return _batch.auc(fpr, tpr)

    def __repr__(self):
        return f"StreamingAUC(pos_label={self.pos_label!r}, n_samples={self.n_samples_})"


# ---------------------------------------------------------------------------
# Rolling-window wrapper
# ---------------------------------------------------------------------------


class RollingMetric:
    """Any streaming metric computed over only the most recent chunks.

    Keeps the last ``window`` chunks in a ``deque``; older chunks drop out
    automatically. ``result()`` rebuilds a fresh metric from the chunks in the
    window, so it works with every metric in this module, including AUC.
    A rolling metric reacts to concept drift, where the cumulative metric
    averages it away.

    Parameters
    ----------
    metric : class or callable
        Something that returns a fresh metric object when called, e.g.
        ``StreamingAccuracy`` or ``lambda: StreamingF1(average="macro")``.
    window : int
        Number of most recent chunks to include.
    **kwargs
        Passed to ``metric`` when it is called.

    Raises
    ------
    TypeError
        If ``metric`` is not callable or does not produce an object with
        ``update`` and ``result``.
    ValueError
        If ``window`` is not a positive integer, or ``result`` is called
        before any chunk.

    Complexity
    ----------
    ``update`` is O(1); ``result`` re-runs the metric on at most ``window``
    chunks. Memory is O(window * chunk size).

    Examples
    --------
    >>> rolling = RollingMetric(StreamingAccuracy, window=2)
    >>> _ = rolling.update([1, 1], [1, 1]).update([1, 1], [0, 0]).update([1, 1], [0, 0])
    >>> rolling.result()  # the perfect first chunk has left the window
    0.0
    """

    def __init__(self, metric, window, **kwargs):
        if not callable(metric):
            raise TypeError(f"metric must be a class or callable; got {type(metric).__name__}")
        if isinstance(window, bool) or not isinstance(window, (int, np.integer)) or window < 1:
            raise ValueError(f"window must be a positive integer; got {window!r}")
        probe = metric(**kwargs)
        if not all(callable(getattr(probe, name, None)) for name in ("update", "result")):
            raise TypeError("metric must create objects with update() and result() methods")
        self.metric = metric
        self.window = int(window)
        self.kwargs = kwargs
        self._chunks = deque(maxlen=self.window)

    def reset(self):
        """Empty the window and return self."""
        self._chunks.clear()
        return self

    def update(self, y_true, y_other):
        """Add one chunk (``y_pred`` or ``y_score``, matching the wrapped metric)."""
        self._chunks.append((np.asarray(y_true), np.asarray(y_other)))
        return self

    @property
    def n_chunks_(self):
        """int: chunks currently inside the window."""
        return len(self._chunks)

    def result(self):
        """Return the wrapped metric's result over the chunks in the window."""
        if not self._chunks:
            raise ValueError("RollingMetric has no chunks yet; call update first")
        fresh = self.metric(**self.kwargs)
        for y_true, y_other in self._chunks:  # at most `window` chunks
            fresh.update(y_true, y_other)
        return fresh.result()

    def __repr__(self):
        return f"RollingMetric(window={self.window}, n_chunks={self.n_chunks_})"