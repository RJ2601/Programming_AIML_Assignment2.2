"""Loop vs vectorised benchmarks for NumCompute-Stream.

Run from the repository root (after ``pip install -e .``):

    python benchmark/stream_loop_vs_vectorised.py           # full run
    python benchmark/stream_loop_vs_vectorised.py --quick   # smaller sizes

Each streaming component is compared with a plain-Python loop version that
computes the same result:

* best_split            loop over every feature and every threshold, scoring
                        each split separately, vs one cumulative sum per feature
* tree predict          walk the tree one row at a time vs moving all rows down
                        level by level
* StreamingStats.update Welford's update one value at a time vs one vectorised
                        chunk summary merged with the parallel formula
* confusion matrix      count (true, pred) pairs in a loop vs one np.bincount
                        per chunk (10 chunks, as in a stream)

Outputs are checked equal before timing (``numcompute.benchmarking.compare``).
Results go to ``benchmark/stream_loop_vs_vectorised.csv`` and ``.md``.
All data comes from ``np.random.default_rng(42)``.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from numcompute.benchmarking import SEED, compare, environment_info
from numcompute_stream.metrics import StreamingConfusionMatrix
from numcompute_stream.stats import StreamingStats
from numcompute_stream.tree import DecisionTreeClassifier, best_split, gini

HERE = Path(__file__).resolve().parent
N_FEATURES = 5


# Loop baselines (deliberately loop-based, for comparison)


def loop_best_split(X, y):
    """Score every feature and every midpoint threshold one at a time."""
    parent, n = gini(y), len(y)
    best_f, best_t, best_gain = -1, np.nan, 1e-12
    for f in range(X.shape[1]):
        values = np.unique(X[:, f])
        for a, b in zip(values[:-1], values[1:]):
            t = a / 2 + b / 2
            mask = X[:, f] <= t
            gain = parent - (mask.sum() * gini(y[mask]) + (~mask).sum() * gini(y[~mask])) / n
            if gain > best_gain + 1e-12:
                best_f, best_t, best_gain = f, t, gain
    return [best_f, best_t]


def vector_best_split(X, y, k):
    split = best_split(X, y, k)
    return [split["feature"], split["threshold"]]


def loop_predict(tree, X):
    out = np.empty(X.shape[0], dtype=np.int64)
    for i, x in enumerate(X):
        node = 0
        while tree.feature_[node] >= 0:
            node = (tree.children_left_[node] if x[tree.feature_[node]] <= tree.threshold_[node]
                    else tree.children_right_[node])
        out[i] = np.argmax(tree.value_[node])
    return out


def loop_welford(chunk_list):
    count, mean, m2 = 0, 0.0, 0.0
    for chunk in chunk_list:
        for x in chunk:
            count += 1
            delta = x - mean
            mean += delta / count
            m2 += delta * (x - mean)
    return [mean, m2 / count]


def vector_welford(chunks):
    stats = StreamingStats()
    for chunk in chunks:
        stats.update(chunk)
    return [float(stats.mean[0]), float(stats.variance[0])]


def loop_confusion(chunk_pairs, k):
    cm = [[0] * k for _ in range(k)]
    for y_true, y_pred in chunk_pairs:
        for t, p in zip(y_true, y_pred):
            cm[t][p] += 1
    return cm


def vector_confusion(chunk_pairs):
    cm = StreamingConfusionMatrix()
    for y_true, y_pred in chunk_pairs:
        cm.update(y_true, y_pred)
    return cm.result()


# Runner


def run(split_sizes, sizes, repeats):
    rng = np.random.default_rng(SEED)
    rows = []

    def record(operation, n, loop_fn, vec_fn):
        result = compare({"loop": loop_fn, "vectorised": vec_fn}, repeats=repeats, number=1)
        by_name = {r["name"]: r for r in result}
        loop_s, vec_s = by_name["loop"]["min"], by_name["vectorised"]["min"]
        rows.append({"operation": operation, "n": n, "loop_s": loop_s, "vectorised_s": vec_s,
                     "speedup": loop_s / vec_s if vec_s > 0 else float("inf")})
        print(f"{operation:<30} n={n:>7,}  loop={loop_s:9.5f}s  vec={vec_s:9.5f}s  "
              f"x{rows[-1]['speedup']:,.1f}")

    for n in split_sizes:
        X = np.round(rng.normal(size=(n, N_FEATURES)), 2)
        y = (X[:, 0] + 0.5 * rng.normal(size=n) > 0).astype(np.int64)
        record("best_split (gini)", n, lambda: loop_best_split(X, y),
               lambda: vector_best_split(X, y, 2))

    X_train = rng.normal(size=(2000, N_FEATURES))
    y_train = (X_train[:, 0] + X_train[:, 1] > 0).astype(np.int64)
    tree = DecisionTreeClassifier(max_depth=8).fit(X_train, y_train)
    for n in sizes:
        X = rng.normal(size=(n, N_FEATURES))
        record("tree predict (depth 8)", n, lambda: loop_predict(tree, X),
               lambda: np.argmax(tree.predict_proba(X), axis=1))

        values = rng.normal(5.0, 2.0, size=n)
        chunks = np.array_split(values, 10)
        chunk_lists = [c.tolist() for c in chunks]
        record("StreamingStats (10 chunks)", n, lambda: loop_welford(chunk_lists),
               lambda: vector_welford(chunks))

        pairs = list(zip(np.array_split(rng.integers(0, 3, size=n), 10),
                         np.array_split(rng.integers(0, 3, size=n), 10)))
        pair_lists = [(t.tolist(), p.tolist()) for t, p in pairs]
        record("confusion matrix (10 chunks)", n, lambda: loop_confusion(pair_lists, 3),
               lambda: vector_confusion(pairs))
    return rows


def write_outputs(rows, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = ["operation", "n", "loop_s", "vectorised_s", "speedup"]
    with open(out_dir / "stream_loop_vs_vectorised.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{row[k]:.6g}" if isinstance(row[k], float) else row[k])
                             for k in fields})
    env = environment_info()
    lines = ["# Loop vs vectorised (NumCompute-Stream)", "",
             "Best of repeated runs (seconds per call), seed 42.", "",
             "| Operation | n | Loop (s) | Vectorised (s) | Speed-up |",
             "| --- | ---: | ---: | ---: | ---: |"]
    lines += [f"| {r['operation']} | {r['n']:,} | {r['loop_s']:.5f} | {r['vectorised_s']:.5f} "
              f"| {r['speedup']:,.1f}x |" for r in rows]
    lines += ["", "Environment: " + ", ".join(f"{k} {v}" for k, v in env.items()), ""]
    (out_dir / "stream_loop_vs_vectorised.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Loop vs vectorised benchmarks")
    parser.add_argument("--quick", action="store_true", help="smaller sizes")
    parser.add_argument("--repeats", type=int, default=3, help="timed rounds per implementation")
    parser.add_argument("--out", type=Path, default=HERE, help="output folder")
    args = parser.parse_args()
    split_sizes = [200, 500] if args.quick else [200, 500, 1_000]
    sizes = [1_000, 10_000] if args.quick else [1_000, 10_000, 100_000]
    rows = run(split_sizes, sizes, args.repeats)
    write_outputs(rows, args.out)
    print(f"\nWrote {args.out / 'stream_loop_vs_vectorised.csv'} and .md")


if __name__ == "__main__":
    main()