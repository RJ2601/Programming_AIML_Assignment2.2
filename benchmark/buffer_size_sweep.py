"""How buffer_size changes streaming accuracy, retraining time and memory.

Run from the repository root, after building the stream dataset:

    python data/make_weather_stream.py
    python benchmark/buffer_size_sweep.py

The same stream (data/weather_stream.csv, chunks of 100 days in date order)
is replayed through the same pipeline for each buffer_size:

    SimpleImputer(mean) -> StandardScaler -> DecisionTreeClassifier(max_depth=5)

using StreamTrainer's test-then-train loop, so every chunk is scored before
the model trains on it. Outputs in benchmark/:

* buffer_size_sweep.csv / .md      one row per buffer_size
* buffer_size_accuracy.png         cumulative accuracy over the stream
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write image files; no window needed

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from numcompute.benchmarking import environment_info  # noqa: E402
from numcompute_stream.io import iter_chunks, load_xy  # noqa: E402
from numcompute_stream.pipeline import Pipeline  # noqa: E402
from numcompute_stream.preprocessing import SimpleImputer, StandardScaler  # noqa: E402
from numcompute_stream.stream import StreamTrainer  # noqa: E402
from numcompute_stream.tree import DecisionTreeClassifier  # noqa: E402
from numcompute_stream.visualise import plot_metric_over_time  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "weather_stream.csv"
FEATURES = ["MinTemp", "MaxTemp", "Rainfall", "WindGustSpeed", "Humidity9am", "Humidity3pm",
            "Pressure9am", "Pressure3pm", "Temp9am", "Temp3pm", "RainToday"]
TARGET = "RainTomorrow"


def make_pipeline(buffer_size):
    return Pipeline([
        ("impute", SimpleImputer(strategy="mean")),
        ("scale", StandardScaler()),
        ("tree", DecisionTreeClassifier(max_depth=5, buffer_size=buffer_size, random_state=42)),
    ])


def run(path, buffer_sizes, chunk_size):
    X, y = load_xy(path, FEATURES, TARGET)
    results, curves = [], {}
    for buffer_size in buffer_sizes:
        trainer = StreamTrainer(make_pipeline(buffer_size), window=10)
        trainer.run(iter_chunks(X, y, chunk_size))
        hist = trainer.history
        tree = trainer.model["tree"]
        scored = hist["scored"]
        results.append({
            "buffer_size": buffer_size,
            "final_cumulative_accuracy": float(hist["cumulative_accuracy"][-1]),
            "mean_chunk_accuracy": float(np.nanmean(hist["chunk_accuracy"])),
            "first_scored_chunk": int(np.argmax(scored)) if scored.any() else -1,
            "n_retrains": int(tree.n_retrains_),
            "total_retrain_s": float(np.sum(tree.retrain_seconds_)),
            "mean_retrain_s": float(np.mean(tree.retrain_seconds_ or [0.0])),
            "peak_memory_kib": float(hist["memory_bytes"].max() / 1024),
        })
        curves[buffer_size] = hist["cumulative_accuracy"]
        r = results[-1]
        print(f"buffer {buffer_size:>5}: cum acc {r['final_cumulative_accuracy']:.3f} | "
              f"retrains {r['n_retrains']:>3} | total retrain {r['total_retrain_s']:.3f}s | "
              f"peak mem {r['peak_memory_kib']:.0f} KiB")
    return results, curves, X.shape[0]


def write_outputs(results, curves, n_rows, chunk_size, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = list(results[0])
    with open(out_dir / "buffer_size_sweep.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for r in results:
            writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})

    lines = ["# buffer_size sweep", "",
             f"{n_rows:,} rows streamed in chunks of {chunk_size}; "
             "pipeline: SimpleImputer -> StandardScaler -> DecisionTreeClassifier(max_depth=5).",
             "", "| buffer_size | final cum. accuracy | mean chunk accuracy | retrains | "
             "total retrain (s) | mean retrain (s) | peak memory (KiB) |",
             "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    lines += [f"| {r['buffer_size']:,} | {r['final_cumulative_accuracy']:.3f} | "
              f"{r['mean_chunk_accuracy']:.3f} | {r['n_retrains']} | {r['total_retrain_s']:.3f} | "
              f"{r['mean_retrain_s']:.4f} | {r['peak_memory_kib']:.0f} |" for r in results]
    env = environment_info()
    lines += ["", "Environment: " + ", ".join(f"{k} {v}" for k, v in env.items()), ""]
    (out_dir / "buffer_size_sweep.md").write_text("\n".join(lines), encoding="utf-8")

    _, ax = plt.subplots(figsize=(9, 4.5))
    for buffer_size, curve in curves.items():
        plot_metric_over_time(curve, title="Cumulative accuracy by buffer_size",
                              ylabel="Cumulative accuracy", ax=ax, label=f"buffer {buffer_size}")
    ax.figure.savefig(out_dir / "buffer_size_accuracy.png", dpi=150, bbox_inches="tight")
    plt.close("all")


def main():
    parser = argparse.ArgumentParser(description="buffer_size sweep on the weather stream")
    parser.add_argument("--data", type=Path, default=DATA, help="stream CSV")
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--buffers", type=int, nargs="+", default=[100, 250, 500, 1000, 2000])
    parser.add_argument("--out", type=Path, default=ROOT / "benchmark")
    args = parser.parse_args()
    if not args.data.exists():
        raise SystemExit(f"{args.data} not found; run python data/make_weather_stream.py first")
    results, curves, n_rows = run(args.data, args.buffers, args.chunk_size)
    write_outputs(results, curves, n_rows, args.chunk_size, args.out)
    print(f"\nWrote buffer_size_sweep.csv, .md and buffer_size_accuracy.png to {args.out}")


if __name__ == "__main__":
    main()