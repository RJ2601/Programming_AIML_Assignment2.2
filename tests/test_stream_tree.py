"""Tests for numcompute_stream.tree."""

import numpy as np
import pytest

from numcompute_stream.tree import DecisionTreeClassifier, best_split, entropy, gini

def _loop_best_split(X, y, k, criterion):
    """Slow reference: score every feature and every midpoint with plain loops."""
    imp = gini if criterion == "gini" else entropy
    parent, n = imp(y), len(y)
    best = (None, None, 1e-12)
    for f in range(X.shape[1]):
        values = np.unique(X[:, f])
        for a, b in zip(values[:-1], values[1:]):
            t = a / 2 + b / 2
            mask = X[:, f] <= t
            gain = parent - (mask.sum() * imp(y[mask]) + (~mask).sum() * imp(y[~mask])) / n
            if gain > best[2] + 1e-12:
                best = (f, t, gain)
    return best


#  impurity


def test_gini_and_entropy_known_values():
    assert gini([0, 0, 1, 1]) == 0.5 and entropy([0, 0, 1, 1]) == 1.0
    assert gini([2, 2, 2]) == 0.0 and entropy([2, 2, 2]) == 0.0
    assert gini([0, 1, 2]) == pytest.approx(2 / 3)
    assert entropy([0, 1, 2, 3]) == pytest.approx(2.0)
    assert gini([]) == 0.0 and entropy([]) == 0.0


def test_impurity_rejects_bad_labels():
    with pytest.raises(ValueError, match="integer class codes"):
        gini([0.5, 1.0])
    with pytest.raises(ValueError, match="1-D"):
        entropy([[0, 1]])


#  best_split


def test_best_split_finds_obvious_threshold():
    X = np.array([[1.0, 5.0], [2.0, 5.0], [8.0, 5.0], [9.0, 5.0]])
    split = best_split(X, np.array([0, 0, 1, 1]), 2)
    assert split["feature"] == 0 and split["threshold"] == 5.0
    assert split["gain"] == pytest.approx(0.5)


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_vectorised_split_matches_loop_reference(criterion):
    rng = np.random.default_rng(42)
    X = np.round(rng.normal(size=(120, 4)), 1)  # rounding creates tied values
    y = (X[:, 2] + 0.3 * rng.normal(size=120) > 0).astype(int) + (X[:, 0] > 1)
    split = best_split(X, y, 3, criterion)
    f, t, gain = _loop_best_split(X, y, 3, criterion)
    assert (split["feature"], split["threshold"]) == (f, t)
    assert split["gain"] == pytest.approx(gain)


def test_ties_pick_lowest_feature_then_lowest_threshold():
    X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])  # both columns identical
    split = best_split(X, np.array([0, 1, 0, 1]), 2)
    assert split["feature"] == 0
    assert split["threshold"] == 0.5  # first of several equally good thresholds


def test_no_split_for_pure_constant_or_tiny_nodes():
    assert best_split(np.array([[1.0], [2.0]]), np.array([1, 1]), 2) is None  # pure
    assert best_split(np.array([[3.0], [3.0]]), np.array([0, 1]), 2) is None  # constant
    assert best_split(np.array([[3.0]]), np.array([0]), 2) is None  # one sample


def test_missing_values_go_to_the_better_side():
    X = np.array([[1.0], [2.0], [np.nan], [8.0], [9.0], [np.nan]])
    y = np.array([0, 0, 1, 1, 1, 1])  # the NaN rows are class 1, like the high values
    split = best_split(X, y, 2)
    assert split["threshold"] == 5.0 and split["missing_left"] is False
    assert split["gain"] == pytest.approx(gini(y))  # a perfect split


def test_max_features_subset_and_errors():
    X = np.array([[1.0, 0.0], [2.0, 1.0], [8.0, 0.0], [9.0, 1.0]])
    y = np.array([0, 0, 1, 1])
    assert best_split(X, y, 2, features=[1]) is None  # column 1 carries no signal
    with pytest.raises(ValueError, match="criterion"):
        best_split(X, y, 2, criterion="log_loss")
    with pytest.raises(ValueError, match="must be"):
        best_split(X, y[:3], 2)

#  DecisionTreeClassifier


def _blobs(n=300, seed=42):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, size=n)
    X = rng.normal(size=(n, 4)) + np.c_[y * 3.0, np.zeros(n), -y * 2.0, np.zeros(n)]
    return X, y


def _predict_one_row_at_a_time(tree, X):
    """Reference traversal with a Python loop per row."""
    out = []
    for x in X:
        node = 0
        while tree.feature_[node] >= 0:
            v = x[tree.feature_[node]]
            go_left = v <= tree.threshold_[node] or (np.isnan(v) and tree.missing_left_[node])
            node = tree.children_left_[node] if go_left else tree.children_right_[node]
        out.append(tree.classes_[np.argmax(tree.value_[node])])
    return np.array(out)


def test_tree_learns_separable_classes():
    X, y = _blobs()
    tree = DecisionTreeClassifier().fit(X, y)
    assert np.mean(tree.predict(X) == y) == 1.0  # unlimited depth fits training data
    proba = tree.predict_proba(X)
    assert proba.shape == (300, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_vectorised_predict_matches_row_by_row_traversal():
    X, y = _blobs()
    tree = DecisionTreeClassifier(max_depth=4).fit(X[:200], y[:200])
    X_test = X[200:].copy()
    X_test[::5, 0] = np.nan  # include missing values
    np.testing.assert_array_equal(tree.predict(X_test), _predict_one_row_at_a_time(tree, X_test))


def test_max_depth_and_min_samples_split_limit_the_tree():
    X, y = _blobs()
    stump = DecisionTreeClassifier(max_depth=1).fit(X, y)
    assert stump.depth_ == 1 and stump.n_nodes_ == 3
    root_only = DecisionTreeClassifier(max_depth=0).fit(X, y)
    assert root_only.n_nodes_ == 1
    assert np.all(root_only.predict(X) == np.bincount(y).argmax())
    big = DecisionTreeClassifier(min_samples_split=1000).fit(X, y)
    assert big.n_nodes_ == 1  # 300 samples < 1000, so the root is never split


def test_max_features_is_reproducible_with_random_state():
    X, y = _blobs()
    a = DecisionTreeClassifier(max_features="sqrt", random_state=0).fit(X, y)
    b = DecisionTreeClassifier(max_features="sqrt", random_state=0).fit(X, y)
    np.testing.assert_array_equal(a.feature_, b.feature_)
    np.testing.assert_array_equal(a.threshold_, b.threshold_)
    assert DecisionTreeClassifier(max_features=0.5).fit(X, y).n_nodes_ > 1


def test_string_labels_constant_target_and_noncontiguous_input():
    X = np.arange(12.0).reshape(6, 2)
    tree = DecisionTreeClassifier().fit(X[:, ::-1], ["a", "a", "a", "b", "b", "b"])
    assert tree.predict(X[:, ::-1][[0, 5]]).tolist() == ["a", "b"]
    same = DecisionTreeClassifier().fit(X, [7, 7, 7, 7, 7, 7])
    assert same.n_nodes_ == 1 and same.predict([[100.0, 0.0]])[0] == 7


def test_tree_errors():
    from numcompute.pipeline import NotFittedError

    with pytest.raises(NotFittedError):
        DecisionTreeClassifier().predict([[1.0]])
    tree = DecisionTreeClassifier().fit([[1.0], [2.0]], [0, 1])
    with pytest.raises(ValueError, match="features"):
        tree.predict([[1.0, 2.0]])
    with pytest.raises(ValueError, match="max_depth"):
        DecisionTreeClassifier(max_depth=-1).fit([[1.0]], [0])
    with pytest.raises(ValueError, match="min_samples_split"):
        DecisionTreeClassifier(min_samples_split=1).fit([[1.0]], [0])
    with pytest.raises(ValueError, match="max_features"):
        DecisionTreeClassifier(max_features=5).fit([[1.0, 2.0]], [0])
    with pytest.raises(ValueError, match="infinite"):
        DecisionTreeClassifier().fit([[np.inf]], [0])
    with pytest.raises(ValueError, match="got 2 and 1"):
        DecisionTreeClassifier().fit([[1.0], [2.0]], [0])

        #  buffered streaming


def test_partial_fit_buffers_until_buffer_size_then_retrains():
    X, y = _blobs()
    tree = DecisionTreeClassifier(max_depth=3, buffer_size=100)
    tree.partial_fit(X[:60], y[:60])
    assert tree.n_retrains_ == 0 and tree.buffer_count_ == 60
    tree.partial_fit(X[60:120], y[60:120])  # 120 >= 100 -> retrain, buffer cleared
    assert tree.n_retrains_ == 1 and tree.buffer_count_ == 0
    assert len(tree.retrain_seconds_) == 1 and tree.last_retrain_seconds_ >= 0


def test_retrain_uses_only_the_buffer_and_equals_fit_on_it():
    X, y = _blobs()
    stream = DecisionTreeClassifier(max_depth=3, buffer_size=100)
    for start in range(0, 200, 50):
        stream.partial_fit(X[start:start + 50], y[start:start + 50])
    batch = DecisionTreeClassifier(max_depth=3).fit(X[100:200], y[100:200])  # second buffer
    np.testing.assert_array_equal(stream.feature_, batch.feature_)
    np.testing.assert_array_equal(stream.threshold_, batch.threshold_)


def test_predict_uses_last_tree_between_retrains():
    X, y = _blobs()
    tree = DecisionTreeClassifier(max_depth=2, buffer_size=100).partial_fit(X[:100], y[:100])
    before = tree.predict(X[200:])
    tree.partial_fit(X[100:150], y[100:150])  # buffered only, no retrain yet
    np.testing.assert_array_equal(tree.predict(X[200:]), before)


def test_predict_before_first_retrain_and_flush():
    from numcompute.pipeline import NotFittedError

    tree = DecisionTreeClassifier(buffer_size=1000).partial_fit([[1.0], [9.0]], [0, 1])
    with pytest.raises(NotFittedError):
        tree.predict([[2.0]])
    tree.flush()  # end of stream: train on what is buffered
    assert tree.n_retrains_ == 1 and tree.predict([[2.0]])[0] == 0


def test_partial_fit_edge_cases():
    tree = DecisionTreeClassifier(buffer_size=2)
    tree.partial_fit(np.empty((0, 2)), [])  # empty chunk: no-op
    tree.partial_fit([[np.nan, 1.0], [5.0, 5.0]], ["a", "a"])  # NaN rows, single class
    assert tree.n_retrains_ == 1 and tree.predict([[0.0, 0.0]])[0] == "a"
    with pytest.raises(ValueError, match="features"):
        tree.partial_fit([[1.0, 2.0, 3.0]], ["a"])
    tree.partial_fit([[1.0, 2.0]], ["a"])
    with pytest.raises(TypeError, match="all-numeric or all-string"):
        tree.partial_fit([[1.0, 2.0]], [3])
    with pytest.raises(ValueError, match="buffer_size"):
        DecisionTreeClassifier(buffer_size=0).partial_fit([[1.0]], [0])
    warm = DecisionTreeClassifier(buffer_size=2).fit([[0.0], [1.0]], [0, 1])
    warm.partial_fit([[2.0], [3.0]], [1, 1])  # partial_fit after fit keeps working
    assert warm.n_retrains_ == 1