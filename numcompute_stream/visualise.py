"""Reusable matplotlib plots for streaming metrics and predictions.

All three functions share the same options so they work the same way in
scripts, notebooks and pipeline logs:

* ``ax``: draw on an existing matplotlib Axes (e.g. a subplot); a new figure
  is created if omitted.
* ``save_path``: also save the figure to this file (PNG, PDF, SVG, ...).
* ``show``: call ``plt.show()`` (for scripts). In a notebook the figure is
  displayed inline automatically, so the default is False.

Each function returns the Axes, so callers can adjust titles, limits or
legends afterwards. NaN values (e.g. chunks that were not scored yet) are
left as gaps in the line rather than drawn as zeros.
"""

import matplotlib.pyplot as plt
import numpy as np

from numcompute.utils import check_array, check_labels, check_same_length

__all__ = ["plot_metric_over_time", "compare_models", "plot_predictions_vs_ground_truth"]


def _series(values, name):
    """Validate a per-chunk metric series as a 1-D float array (NaN allowed)."""
    values = check_array(values, dtype=np.float64, allow_inf=False)
    if values.ndim != 1:
        raise ValueError(f"{name} must be 1-D (one value per chunk); got shape {values.shape}")
    return values


def _axes(ax):
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))
    return ax


def _finish(ax, save_path, show):
    ax.grid(True, alpha=0.3)
    if save_path is not None:
        ax.figure.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return ax


def plot_metric_over_time(metric_values, title="Metric over time", ylabel="Accuracy",
                          xlabel="Chunk", ax=None, save_path=None, show=False, label=None):
    """Plot one metric across the chunks of a stream.

    Parameters
    ----------
    metric_values : array_like, shape (n_chunks,)
        One value per chunk, e.g. ``trainer.history["cumulative_accuracy"]``.
        NaN entries are drawn as gaps.
    title, ylabel, xlabel : str
        Figure title and axis labels.
    ax : matplotlib Axes, optional
        Axes to draw on; a new figure is created if None.
    save_path : str or path-like, optional
        Save the figure to this file.
    show : bool, default False
        Call ``plt.show()`` after drawing.
    label : str, optional
        Legend label for the line.

    Returns
    -------
    ax : matplotlib Axes

    Raises
    ------
    TypeError
        If the values are not numeric.
    ValueError
        If the values are not 1-D or contain infinity.

    Complexity
    ----------
    O(n_chunks).

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> ax = plot_metric_over_time([0.6, 0.7, 0.75], title="Accuracy")
    >>> ax.get_title()
    'Accuracy'
    """
    values = _series(metric_values, "metric_values")
    ax = _axes(ax)
    ax.plot(np.arange(values.shape[0]), values, marker="o", markersize=3, label=label)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if label is not None:
        ax.legend()
    return _finish(ax, save_path, show)


def compare_models(metric1, metric2, labels=("Model 1", "Model 2"), title="Model comparison",
                   ylabel="Accuracy", xlabel="Chunk", ax=None, save_path=None, show=False):
    """Plot the same streaming metric for two models on one chart.

    Typical use: two trees with different ``buffer_size`` values, or a
    cumulative versus a rolling accuracy.

    Parameters
    ----------
    metric1, metric2 : array_like, shape (n_chunks,)
        Per-chunk values of the two models; they must have the same length.
    labels : sequence of two str, default ("Model 1", "Model 2")
        Legend labels.
    title, ylabel, xlabel : str
    ax : matplotlib Axes, optional
    save_path : str or path-like, optional
    show : bool, default False

    Returns
    -------
    ax : matplotlib Axes

    Raises
    ------
    ValueError
        If the series differ in length, are not 1-D, or ``labels`` does not
        have exactly two entries.

    Complexity
    ----------
    O(n_chunks).

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> ax = compare_models([0.6, 0.7], [0.5, 0.8], labels=("buffer 200", "buffer 1000"))
    >>> [line.get_label() for line in ax.get_lines()]
    ['buffer 200', 'buffer 1000']
    """
    a, b = _series(metric1, "metric1"), _series(metric2, "metric2")
    check_same_length(a, b)
    if len(labels) != 2:
        raise ValueError(f"labels must have exactly two entries; got {len(labels)}")
    ax = _axes(ax)
    x = np.arange(a.shape[0])
    ax.plot(x, a, marker="o", markersize=3, label=str(labels[0]))
    ax.plot(x, b, marker="s", markersize=3, label=str(labels[1]))
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    return _finish(ax, save_path, show)


def plot_predictions_vs_ground_truth(y_true, y_pred, title="Predictions vs ground truth",
                                     max_points=200, ax=None, save_path=None, show=False):
    """Compare predicted and true class labels sample by sample.

    True labels are drawn as a line and predictions as dots; wrong
    predictions are marked with a red cross, so error patterns within the
    latest chunk are easy to spot. The title reports the chunk accuracy.

    Parameters
    ----------
    y_true, y_pred : array_like, shape (n_samples,)
        True and predicted labels (numbers or strings), e.g.
        ``trainer.last_y_true_`` and ``trainer.last_y_pred_``.
    title : str
    max_points : int, default 200
        Plot at most this many samples (the first ones) to keep it readable.
    ax : matplotlib Axes, optional
    save_path : str or path-like, optional
    show : bool, default False

    Returns
    -------
    ax : matplotlib Axes

    Raises
    ------
    TypeError
        If labels mix numbers and strings.
    ValueError
        If lengths differ, inputs are empty, or ``max_points`` < 1.

    Complexity
    ----------
    O(n log n) to encode the labels.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> ax = plot_predictions_vs_ground_truth(["no", "yes", "yes"], ["no", "no", "yes"])
    >>> "67%" in ax.get_title()
    True
    """
    y_true, y_pred = check_labels(y_true), check_labels(y_pred)
    check_same_length(y_true, y_pred)
    if y_true.shape[0] == 0:
        raise ValueError("y_true and y_pred must contain at least one sample")
    bad_type = isinstance(max_points, bool) or not isinstance(max_points, (int, np.integer))
    if bad_type or max_points < 1:
        raise ValueError(f"max_points must be a positive integer; got {max_points!r}")
    if (y_true.dtype.kind in "USO") != (y_pred.dtype.kind in "USO"):
        raise TypeError("y_true and y_pred must both be numeric or both be strings")

    accuracy = float(np.mean(y_true == y_pred))
    y_true, y_pred = y_true[:max_points], y_pred[:max_points]
    classes, codes = np.unique(np.concatenate([y_true, y_pred]), return_inverse=True)
    t, p = codes[: y_true.shape[0]], codes[y_true.shape[0]:]
    x = np.arange(t.shape[0])
    wrong = t != p

    ax = _axes(ax)
    ax.step(x, t, where="mid", color="black", linewidth=1, label="ground truth")
    ax.scatter(x, p, s=12, color="tab:blue", label="prediction", zorder=3)
    ax.scatter(x[wrong], p[wrong], s=40, color="tab:red", marker="x", label="wrong", zorder=4)
    ax.set_yticks(np.arange(classes.shape[0]))
    ax.set_yticklabels([str(c) for c in classes])
    ax.set_xlabel("Sample in chunk")
    ax.set_ylabel("Class")
    ax.set_title(f"{title} (accuracy {accuracy:.0%})")
    ax.legend(loc="upper right")
    return _finish(ax, save_path, show)