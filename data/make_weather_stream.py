"""Build data/weather_stream.csv from Kaggle's "Rain in Australia" file.

Source: weatherAUS.csv from https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package
(Bureau of Meteorology daily observations). Put it in data/ and run, from the
repository root:

    python data/make_weather_stream.py

What it does:

* keeps five large cities, so the stream mixes climates;
* drops rows with no RainTomorrow label (the target);
* sorts by date, so the file reads like a real stream arriving day by day;
* keeps the first 20,000 rows;
* writes numeric features (missing cells stay empty, i.e. NaN when loaded),
  RainToday as 1/0, and RainTomorrow as "Yes"/"No".

Only the Python standard library's csv module is used here; this is a one-off
data-preparation script, not part of the package.
"""

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "weatherAUS.csv"
TARGET = HERE / "weather_stream.csv"

CITIES = {"Adelaide", "Melbourne", "Sydney", "Perth", "Brisbane"}
NUMERIC = ["MinTemp", "MaxTemp", "Rainfall", "WindGustSpeed", "Humidity9am", "Humidity3pm",
           "Pressure9am", "Pressure3pm", "Temp9am", "Temp3pm"]
MAX_ROWS = 20_000


def clean(value):
    """Kaggle marks missing cells as 'NA'; write them as empty cells."""
    return "" if value in ("NA", "") else value


def main():
    if not SOURCE.exists():
        sys.exit(f"Missing {SOURCE}. Download weatherAUS.csv from Kaggle into data/ first.")
    with open(SOURCE, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh)
                if r["Location"] in CITIES and r["RainTomorrow"] in ("Yes", "No")]
    rows.sort(key=lambda r: (r["Date"], r["Location"]))
    rows = rows[:MAX_ROWS]

    header = ["Date", "Location"] + NUMERIC + ["RainToday", "RainTomorrow"]
    with open(TARGET, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for r in rows:
            rain_today = {"Yes": "1", "No": "0"}.get(r["RainToday"], "")
            writer.writerow([r["Date"], r["Location"]] + [clean(r[c]) for c in NUMERIC]
                            + [rain_today, r["RainTomorrow"]])
    rainy = sum(r["RainTomorrow"] == "Yes" for r in rows)
    print(f"Wrote {len(rows):,} rows to {TARGET} ({rows[0]['Date']} to {rows[-1]['Date']}, "
          f"{rainy / len(rows):.1%} rainy next day)")


if __name__ == "__main__":
    main()