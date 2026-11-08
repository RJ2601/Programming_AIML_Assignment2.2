"""Tests for numcompute_stream.visualise (non-interactive Agg backend)."""

import matplotlib

matplotlib.use("Agg")  # no window: draw to memory only

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from numcompute_stream.visualise import (  # noqa: E402
    compare_models,
    plot_metric_over_time,
    plot_predictions_vs_ground_truth,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_metric_over_time_draws_values_with_nan_gaps(tmp_path):
    values = [np.nan, 0.6, 0.7, 0.72]  # first chunk was not scored yet
    out = tmp_path / "acc.png"
    ax = plot_metric_over_time(values, title="Cumulative accuracy", ylabel="acc", save_path=out)
    np.testing.assert_array_equal(ax.get_lines()[0].get_ydata(), values)
    assert ax.get_title() == "Cumulative accuracy" and ax.get_ylabel() == "acc"
    assert out.exists() and out.stat().st_size > 0


def test_compare_models_two_labelled_lines_on_given_axes():
    _, ax = plt.subplots()
    returned = compare_models([0.5, 0.6, 0.7], [0.55, 0.65, 0.6],
                              labels=("buffer 200", "buffer 1000"), ax=ax)
    assert returned is ax
    assert [line.get_label() for line in ax.get_lines()] == ["buffer 200", "buffer 1000"]


def test_predictions_vs_truth_marks_errors_and_accuracy():
    y_true = np.array(["no", "yes", "yes", "no"])
    y_pred = np.array(["no", "no", "yes", "no"])
    ax = plot_predictions_vs_ground_truth(y_true, y_pred)
    assert "75%" in ax.get_title()
    wrong = ax.collections[1].get_offsets()  # the red crosses
    assert wrong.shape == (1, 2) and wrong[0, 0] == 1
    assert [t.get_text() for t in ax.get_yticklabels()] == ["no", "yes"]


def test_visualise_errors():
    with pytest.raises(ValueError, match="1-D"):
        plot_metric_over_time([[0.1, 0.2]])
    with pytest.raises(ValueError, match="got 2 and 3"):
        compare_models([0.1, 0.2], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="two entries"):
        compare_models([0.1], [0.2], labels=("only one",))
    with pytest.raises(ValueError, match="max_points"):
        plot_predictions_vs_ground_truth([0, 1], [0, 1], max_points=0)
    with pytest.raises(TypeError, match="both be numeric"):
        plot_predictions_vs_ground_truth([0, 1], ["a", "b"])