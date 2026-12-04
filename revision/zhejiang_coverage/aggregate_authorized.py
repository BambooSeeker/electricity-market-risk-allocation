"""Build a pooled coverage table from the authorized frozen evaluation records."""
import argparse
import csv
from collections import defaultdict
from datetime import datetime
from decimal import Decimal
from pathlib import Path


def aggregate(source):
    groups = defaultdict(list)
    seen = set()
    with source.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            time = datetime.fromisoformat(row["time"])
            month = row["test_month"]
            if time in seen or time.strftime("%Y-%m") != month:
                raise ValueError("Nonunique time or inconsistent cohort")
            seen.add(time)
            score = Decimal(row["c22_deep_w20"])
            depth = Decimal(row["negative_excess"])
            if not score.is_finite() or not depth.is_finite() or depth < 0:
                raise ValueError("Invalid score or excess")
            milli = int((depth * 1000).to_integral_value())
            if abs(depth * 1000 - milli) >= Decimal("0.000001"):
                raise ValueError("Depth is off the input precision grid")
            event = int(row["negative_tail"])
            flag = row["full_alert"]
            if event not in (0, 1) or (milli and not event) or flag not in ("True", "False"):
                raise ValueError("Invalid event, depth or selection flag")
            groups[month].append((score, time, event, milli, flag == "True"))
    bands = [[0, 0, 0] for _ in range(5)]
    cuts = (10, 20, 30, 40, 100)
    for cohort in groups.values():
        ordered = sorted(cohort, key=lambda r: (-r[0], r[1]))
        limits = [(len(ordered) * c + 99) // 100 for c in cuts]
        for i, (_, _, event, milli, selected) in enumerate(ordered):
            if selected != (i < limits[2]):
                raise ValueError("Reconstructed selection differs from the frozen 30% list")
            band = bands[next(j for j, limit in enumerate(limits) if i < limit)]
            band[0] += 1
            band[1] += event
            band[2] += milli
    return [(lo, hi, n, h, f"{Decimal(e).scaleb(-3):.3f}")
            for lo, hi, (n, h, e) in zip((0,) + cuts[:-1], cuts, bands)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() == args.input.resolve():
        parser.error("Input and output must be different files")
    rows = aggregate(args.input)
    if any(min(h, n-h) < 20 for _, _, n, h, _ in rows):
        parser.error("Small pooled cell: do not export without separate disclosure review")
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["lower_pct", "upper_pct", "intervals", "events", "threshold_excess"])
        writer.writerows(rows)
