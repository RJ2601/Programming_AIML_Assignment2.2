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

import numpy as np

from numcompute import metrics as _batch
from numcompute.metrics import UndefinedMetricWarning, _check_label_pair, _safe_divide

__all__ = [
    "UndefinedMetricWarning",
    "StreamingConfusionMatrix",
    "StreamingAccuracy",
    "StreamingPrecision",
    "StreamingRecall",
    "StreamingF1",
]

_AVERAGES = ("binary", "macro", "micro")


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
        chunk_classes = np.union1d(y_true, y_pred)
        if self.classes_ is None:
            self._grow(chunk_classes)
        else:
            if (self.classes_.dtype.kind in "USO") != (chunk_classes.dtype.kind in "USO"):
                raise TypeError(
                    f"chunk labels of dtype {chunk_classes.dtype} do not match earlier "
                    f"labels of dtype {self.classes_.dtype}"
                )
            classes = np.union1d(self.classes_, chunk_classes)
            if classes.shape[0] != self.classes_.shape[0]:
                self._grow(classes)
        self._matrix += _batch.confusion_matrix(y_true, y_pred, labels=self.classes_)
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