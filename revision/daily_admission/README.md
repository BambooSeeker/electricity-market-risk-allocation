# Day-ahead admission and computational profiling

Use the two public NYISO files in ../nyiso_temporal/data; no Zhejiang records are needed. From this directory, run:

```text
python sequential_r17.py --data ../nyiso_temporal/data --out results
python sequential_r17.py --data ../nyiso_temporal/data --out results --models models --family HGB
python sequential_r17.py --data ../nyiso_temporal/data --out results --models models --family QuantileMLP
python sequential_r17.py --data ../nyiso_temporal/data --out results --models models --family Diffusion
```

The first run requires Python 3.12, pandas, numpy and the America/New_York timezone database (tzdata on Windows). The three optional profiles also require torch, scikit-learn, threadpoolctl and psutil; peak working set is measured on Windows. Each model invocation starts a fresh CPU process. Use expected/zone_month.csv and expected/daily.csv for the historical-score replay; elapsed time and memory necessarily vary by machine. Model files retain the archived fitting and forward routines, without repository-specific data-loading imports. The restricted Zhejiang fold is not part of this public experiment.

Decision time is a study scenario, 23:55 local time on the preceding day with a one-minute local computation allowance. Hour count follows the published delivery calendar as represented by the local time zone. Historical inputs end two calendar dates before delivery. The retrospective monthly comparator uses the same interval scores but commits the list after all scores in a month are available. The archive has no settlement publication-vintage history; the replay assumes the specified lagged values are available. Offline data acquisition, feed outages and external messaging are outside the latency measurement.
