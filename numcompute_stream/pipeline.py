"""Pipeline that supports partial_fit across transformers and a final model.

Extends ``numcompute.pipeline.Pipeline`` (fit, transform, predict, step
validation) with streaming training:

    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("model", DecisionTreeClassifier(max_depth=5, buffer_size=500)),
    ])
    for X_chunk, y_chunk in stream:
        pipe.partial_fit(X_chunk, y_chunk)

For each chunk, every transformer first updates its running statistics with
``partial_fit`` and then transforms the chunk, so the next transformer always
sees data processed with everything learnt so far.

Buffered models (anything with a ``buffer_size``, such as the decision tree)
need care: if each chunk were transformed on arrival, the buffer would mix rows
scaled with older and newer statistics, so one raw value could become two
different numbers. The pipeline therefore keeps the *raw* rows of the current
buffer, and when ``buffer_size`` is reached it transforms the whole buffer with
the latest statistics and hands it to the model in one call, which retrains it.
Models without a buffer simply receive each transformed chunk.
"""

import numpy as np

from numcompute import pipeline as _batch
from numcompute.pipeline import _has

__all__ = ["Pipeline"]


class Pipeline(_batch.Pipeline):
    """Chain of steps that can be trained in one batch or chunk by chunk.

    Parameters
    ----------
    steps : list of (str, component) tuples
        All steps except the last need ``fit`` and ``transform`` (and
        ``partial_fit`` for streaming); the last step needs ``fit`` (and
        ``partial_fit`` for streaming), and may be a transformer or a model.

    Raises
    ------
    TypeError
        If a step is not a (name, component) tuple, misses a required method,
        or (in ``partial_fit``) a step has no ``partial_fit``.
    ValueError
        If ``steps`` is empty or two steps share a name.

    Complexity
    ----------
    The sum of the steps' own costs per chunk.

    Examples
    --------
    >>> import numpy as np
    >>> from numcompute_stream.preprocessing import StandardScaler
    >>> from numcompute_stream.tree import DecisionTreeClassifier
    >>> pipe = Pipeline([("scale", StandardScaler()),
    ...                  ("model", DecisionTreeClassifier(max_depth=2, buffer_size=4))])
    >>> _ = pipe.partial_fit([[1.0], [2.0]], [0, 0]).partial_fit([[8.0], [9.0]], [1, 1])
    >>> pipe.predict([[0.0], [10.0]])
    array([0, 1])
    """

    @property
    def buffer_count_(self):
        """int: raw samples waiting for the final model's next retrain."""
        return sum(chunk.shape[0] for chunk in getattr(self, "_raw_X", []))

    def partial_fit(self, X, y=None):
        """Update every step with one chunk.

        Transformers are updated immediately. A buffered final model is
        retrained on the whole raw buffer, transformed with the latest
        statistics, once ``buffer_size`` samples have arrived.

        Parameters
        ----------
        X : array_like, shape (n_samples, n_features)
            The new rows.
        y : array_like, shape (n_samples,), optional
            Labels, passed to every step (transformers ignore them).

        Returns
        -------
        self : Pipeline
        """
        missing = [name for name, step in self.steps if not _has(step, "partial_fit")]
        if missing:
            raise TypeError(f"steps {missing} do not support partial_fit")
        raw = X
        for _, step in self.steps[:-1]:
            step.partial_fit(X, y)
            X = step.transform(X)
        model = self.steps[-1][1]
        self.fitted_ = True
        if getattr(model, "buffer_size", None) is None or y is None:
            model.partial_fit(X, y)
            return self

        if not hasattr(self, "_raw_X"):
            self._raw_X, self._raw_y = [], []
        self._raw_X.append(np.asarray(raw))
        self._raw_y.append(np.asarray(y))
        if self.buffer_count_ >= model.buffer_size:
            X_all = self._transform_intermediate(np.concatenate(self._raw_X, axis=0))
            y_all = np.concatenate(self._raw_y, axis=0)
            self._raw_X, self._raw_y = [], []
            model.partial_fit(X_all, y_all)  # >= buffer_size, so the model retrains now
        return self

    def flush(self):
        """Retrain the final model now on the raw buffer (e.g. at the end of a stream).

        Returns
        -------
        self : Pipeline
        """
        model = self.steps[-1][1]
        if getattr(self, "_raw_X", None):
            X_all = self._transform_intermediate(np.concatenate(self._raw_X, axis=0))
            y_all = np.concatenate(self._raw_y, axis=0)
            self._raw_X, self._raw_y = [], []
            model.partial_fit(X_all, y_all)
        if _has(model, "flush"):
            model.flush()
        return self

    def predict_proba(self, X):
        """Transform X with the earlier steps, then call the last step's predict_proba.

        Raises
        ------
        TypeError
            If the last step has no ``predict_proba``.
        """
        last_name, last = self.steps[-1]
        if not _has(last, "predict_proba"):
            raise TypeError(f"final step {last_name!r} has no predict_proba")
        return last.predict_proba(self._transform_intermediate(X))

    def __getitem__(self, key):
        """pipe[0], pipe["scale"] or pipe[:2] (a smaller streaming Pipeline)."""
        if isinstance(key, slice):
            return Pipeline(self.steps[key])
        return super().__getitem__(key)