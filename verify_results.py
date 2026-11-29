"""Reconstruct reported gross portfolio returns from quarterly research outputs."""
import csv
from math import prod, isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"


def rows(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def cumulative(records, column):
    return prod(1 + float(row[column]) for row in records) - 1


def check(label, actual, expected):
    if not isclose(actual, expected, abs_tol=0.00006):
        raise ValueError(f"{label}: expected {expected:.2%}, found {actual:.2%}")
    print(f"{label}: {actual:.2%}")


def main():
    history = [r for r in rows("historical/quarterly_portfolio_results.csv") if r["model"] == "RF"]
    public = [r for r in rows("public/quarterly_results.csv") if r["top_actual"]]
    if len(history) != 67 or len(public) != 11:
        raise ValueError("Unexpected number of completed quarters")
    for col, expected in [("top_actual", .1533), ("bench_ret", .1303), ("bottom_actual", .1097)]:
        annual = (1 + cumulative(history, col)) ** (4 / len(history)) - 1
        check(f"Historical annualized {col}", annual, expected)
    for period, sample, targets in [
        ("2024Q1", [r for r in public if r["holding_quarter"] == "2024Q1"], (.0943, .1056, .1289)),
        ("2025Q1–2026Q3", [r for r in public if r["holding_quarter"] >= "2025Q1"], (.7338, .3290, .6818)),
        ("All completed quarters", public, (.7589, .6616, .9051)),
    ]:
        for col, expected in zip(("top_actual", "index_total_return", "largest30_actual"), targets):
            check(f"{period} {col}", cumulative(sample, col), expected)


if __name__ == "__main__":
    main()
