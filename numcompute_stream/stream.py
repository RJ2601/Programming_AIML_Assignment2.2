"""StreamTrainer: test-then-train loop with per-chunk metric and memory logging.

A data stream is processed one chunk at a time with the *prequential*
("test-then-train") protocol:

1. ``score_chunk``: predict the new chunk with the current model and update
   the metrics. The model has never seen these rows, so the score is an
   honest estimate of performance on new data.
2. ``fit_chunk``: train on the same chunk with ``partial_fit``.

Every chunk adds one row to the log: the chunk's own score, the cumulative
score over the whole stream so far, an optional rolling-window score, whether
the model retrained, how long training and scoring took, and the model's
memory footprint.
"""

import time

import numpy as np

from numcompute.pipeline import NotFittedError

from .metrics import RollingMetric, StreamingAccuracy

__all__ = ["StreamTrainer", "memory_footprint"]


def memory_footprint(obj, _seen=None):
    """Approximate bytes held in NumPy arrays inside an object.

    Walks the object's attributes, lists, tuples and dicts (each object once)
    and adds up ``ndarray.nbytes``. This counts the model's retained state,
    such as tree node arrays, running statistics and buffered chunks, which
    is what grows or shrinks in a streaming setting.

    Parameters
    ----------
    obj : object
        A model, pipeline, metric, or any container of them.

    Returns
    -------
    nbytes : int

    Complexity
    ----------
    O(number of reachable objects).

    Examples
    --------
    >>> memory_footprint({"a": np.zeros(10), "b": [np.zeros(5, dtype=np.int32)]})
    100
    """
    seen = set() if _seen is None else _seen
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if isinstance(obj, dict):
        return sum(memory_footprint(v, seen) for v in obj.values())
    if isinstance(obj, (list, tuple, set)):
        return sum(memory_footprint(v, seen) for v in obj)
    if hasattr(obj, "__dict__") and not isinstance(obj, type):
        return memory_footprint(vars(obj), seen)
    return 0


def _final_estimator(model):
    steps = getattr(model, "steps", None)
    return steps[-1][1] if steps else model


class StreamTrainer:
    """Train and evaluate a model on a stream of chunks, logging every step.

    Parameters
    ----------
    model : estimator or Pipeline
        Needs ``partial_fit(X, y)`` and ``predict(X)``.
    metrics : dict of {str: class or callable}, optional
        Metrics to track, each called with no arguments to make a fresh
        streaming metric. Defaults to ``{"accuracy": StreamingAccuracy}``.
    window : int, optional
        If given, also log each metric over the last ``window`` scored chunks.
    verbose : bool, default False
        Print one line per chunk.

    Attributes
    ----------
    log_ : list of dict
        One entry per processed chunk (see :meth:`process_chunk`).
    last_y_true_, last_y_pred_ : ndarray
        Labels and predictions of the most recently scored chunk.

    Raises
    ------
    TypeError
        If ``model`` lacks ``partial_fit``/``predict`` or a metric is not
        callable.

    Complexity
    ----------
    Per chunk: one ``predict`` plus one ``partial_fit``, plus O(k^2) metric
    updates; the log grows by one row per chunk.

    Examples
    --------
    >>> from numcompute_stream.tree import DecisionTreeClassifier
    >>> X = np.r_[np.zeros((50, 1)), np.ones((50, 1))]
    >>> y = np.r_[np.zeros(50, int), np.ones(50, int)]
    >>> order = np.random.default_rng(0).permutation(100)
    >>> trainer = StreamTrainer(DecisionTreeClassifier(buffer_size=20))
    >>> log = trainer.run(zip(np.array_split(X[order], 5), np.array_split(y[order], 5)))
    >>> [row["retrained"] for row in log]
    [True, True, True, True, True]
    >>> log[-1]["cumulative_accuracy"]
    1.0
    """

    def __init__(self, model, metrics=None, window=None, verbose=False):
        for method in ("partial_fit", "predict"):
            if not callable(getattr(model, method, None)):
                raise TypeError(f"model must implement {method}; got {type(model).__name__}")
        metrics = {"accuracy": StreamingAccuracy} if metrics is None else dict(metrics)
        for name, factory in metrics.items():
            if not callable(factory):
                raise TypeError(f"metric {name!r} must be a class or callable")
        self.model = model
        self.metrics = metrics
        self.window = window
        self.verbose = verbose
        self.reset()

    def reset(self):
        """Clear the metrics and the log (the model is left as it is)."""
        self._cumulative = {name: make() for name, make in self.metrics.items()}
        self._rolling = (
            {name: RollingMetric(make, self.window) for name, make in self.metrics.items()}
            if self.window else {}
        )
        self.log_ = []
        self.last_y_true_ = None
        self.last_y_pred_ = None
        return self

    #  the steps

    def score_chunk(self, X, y):
        """Predict a chunk with the current model and update the metrics.

        Parameters
        ----------
        X : array_like, shape (n_samples, n_features)
        y : array_like, shape (n_samples,)

        Returns
        -------
        scores : dict or None
            ``{"chunk_<metric>": ..., "cumulative_<metric>": ...}`` (plus
            ``"rolling_<metric>"`` with a window), or None if the model has
            not been trained yet, in which case nothing is updated.
        """
        try:
            y_pred = self.model.predict(X)
        except NotFittedError:
            return None
        y = np.asarray(y)
        self.last_y_true_, self.last_y_pred_ = y, y_pred
        scores = {}
        for name, make in self.metrics.items():
            scores[f"chunk_{name}"] = make().update(y, y_pred).result()
            scores[f"cumulative_{name}"] = self._cumulative[name].update(y, y_pred).result()
            if self._rolling:
                scores[f"rolling_{name}"] = self._rolling[name].update(y, y_pred).result()
        return scores

    def fit_chunk(self, X, y):
        """Train the model on one chunk with ``partial_fit``.

        Returns
        -------
        info : dict
            ``{"fit_seconds": float, "retrained": bool}``. ``retrained`` is
            True when the model's ``n_retrains_`` counter went up (always
            False for models without one).
        """
        estimator = _final_estimator(self.model)
        before = getattr(estimator, "n_retrains_", 0)
        start = time.perf_counter()
        self.model.partial_fit(X, y)
        elapsed = time.perf_counter() - start
        return {"fit_seconds": elapsed, "retrained": getattr(estimator, "n_retrains_", 0) > before}

    def process_chunk(self, X, y):
        """Test-then-train one chunk and append a row to ``log_``.

        Returns
        -------
        row : dict
            ``chunk`` (index), ``n_samples``, ``scored`` (bool), the metric
            scores (NaN when not scored), ``fit_seconds``, ``score_seconds``,
            ``retrained``, ``n_retrains`` and ``memory_bytes``.
        """
        start = time.perf_counter()
        scores = self.score_chunk(X, y)
        score_seconds = time.perf_counter() - start
        info = self.fit_chunk(X, y)
        row = {
            "chunk": len(self.log_),
            "n_samples": int(np.shape(y)[0]),
            "scored": scores is not None,
        }
        for name in self.metrics:
            for prefix in ("chunk", "cumulative") + (("rolling",) if self._rolling else ()):
                key = f"{prefix}_{name}"
                row[key] = scores[key] if scores else float("nan")
        row.update(info)
        row["score_seconds"] = score_seconds
        row["n_retrains"] = getattr(_final_estimator(self.model), "n_retrains_", 0)
        row["memory_bytes"] = memory_footprint(self.model)
        self.log_.append(row)
        if self.verbose:
            first = next(iter(self.metrics))
            print(
                f"chunk {row['chunk']:3d} | n={row['n_samples']:5d} | "
                f"{first} {row[f'chunk_{first}']:.3f} (cum {row[f'cumulative_{first}']:.3f}) | "
                f"retrained={row['retrained']} | mem={row['memory_bytes'] / 1024:.1f} KiB"
            )
        return row

    def run(self, chunks):
        """Process every ``(X_chunk, y_chunk)`` pair from an iterable.

        Returns
        -------
        log : list of dict
            ``log_`` after the last chunk.
        """
        for X_chunk, y_chunk in chunks:  # one iteration per chunk of the stream
            self.process_chunk(X_chunk, y_chunk)
        return self.log_

    @property
    def history(self):
        """dict of {str: ndarray}: the log as columns, ready for plotting."""
        if not self.log_:
            return {}
        return {key: np.array([row[key] for row in self.log_]) for key in self.log_[0]}