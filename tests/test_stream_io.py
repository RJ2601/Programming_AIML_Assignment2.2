"""Tests for numcompute_stream.io (CSV loading and chunking)."""

import numpy as np
import pytest

from numcompute_stream.io import iter_chunks, load_xy


@pytest.fixture
def csv_file(tmp_path):
    path = tmp_path / "weather.csv"
    path.write_text(
        "Date,Humidity3pm,Rainfall,RainTomorrow\n"
        "2015-01-01,40,0.0,No\n"
        "2015-01-02,,1.2,Yes\n"
        "2015-01-03,85,4.5,Yes\n"
    )
    return path


def test_load_xy_reads_named_columns_with_missing_cells(csv_file):
    X, y = load_xy(csv_file, ["Humidity3pm", "Rainfall"], "RainTomorrow")
    assert X.shape == (3, 2) and np.isnan(X[1, 0])
    np.testing.assert_allclose(X[:, 1], [0.0, 1.2, 4.5])
    assert y.tolist() == ["No", "Yes", "Yes"]


def test_load_xy_single_feature_and_errors(csv_file):
    X, _ = load_xy(csv_file, ["Rainfall"], "RainTomorrow")
    assert X.shape == (3, 1)
    with pytest.raises(ValueError, match="not in the file header"):
        load_xy(csv_file, ["Sunshine"], "RainTomorrow")
    with pytest.raises(ValueError, match="at least one"):
        load_xy(csv_file, [], "RainTomorrow")


def test_iter_chunks_keeps_order_and_last_chunk_smaller():
    X = np.arange(14.0).reshape(7, 2)
    y = np.arange(7)
    chunks = list(iter_chunks(X, y, 3))
    assert [len(c[1]) for c in chunks] == [3, 3, 1]
    np.testing.assert_array_equal(np.concatenate([c[1] for c in chunks]), y)
    with pytest.raises(ValueError, match="chunk_size"):
        iter_chunks(X, y, 0)
    with pytest.raises(ValueError, match="got 7 and 6"):
        iter_chunks(X, y[:6], 2)