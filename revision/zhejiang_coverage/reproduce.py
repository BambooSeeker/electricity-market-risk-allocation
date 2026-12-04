"""Pool counts and threshold excess to evaluate the published Zhejiang full ranking."""
import csv
from decimal import Decimal
from pathlib import Path


def profile(path):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if [(int(r["lower_pct"]), int(r["upper_pct"])) for r in rows] != [
        (0, 10), (10, 20), (20, 30), (30, 40), (40, 100)
    ]:
        raise ValueError("Expected five ordered, non-overlapping bands covering 0-100%")
    n = hits = 0
    depth = Decimal(0)
    cum = []
    for row in rows:
        count, events = int(row["intervals"]), int(row["events"])
        excess = Decimal(row["threshold_excess"])
        if count <= 0 or not 0 <= events <= count or not excess.is_finite() or excess < 0:
            raise ValueError("Invalid band totals")
        n, hits, depth = n + count, hits + events, depth + excess
        cum.append((int(row["upper_pct"]), n, hits, depth))
    if not hits or not depth:
        raise ValueError("Coverage denominators must be positive")
    return [(b, k, h, e, Decimal(100)*h/hits, 100*e/depth) for b, k, h, e in cum]


if __name__ == "__main__":
    result = profile(Path(__file__).with_name("bands.csv"))
    _, total, events, excess, _, _ = result[-1]
    print(f"All intervals: {total}; tail events: {events}; threshold excess: {excess} CNY/MWh")
    print("Capacity   Intervals    Events   Captured excess     Recall   ExcessShare")
    for b, k, h, e, rec, es in result:
        print(f"{b:>7}% {k:>10} {h:>9} {e:>17.3f} {rec:>9.2f}% {es:>12.2f}%")
