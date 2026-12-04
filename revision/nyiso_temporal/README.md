# NYISO temporal validation: July 2025 to June 2026

The historical spread ranking and its local tail-frequency adjustment are evaluated on the same 11 NYISO zones. All inputs, source code and reference totals needed for the replay are included. The replay does not use Zhejiang data or require network access after dependencies are installed.

## Run

Tested on Python 3.12. From this directory run:

    python -m pip install -r requirements.txt
    python nyiso_temporal_replay.py

## Inputs and split

* data/history_2025.csv.gz: matched 2025 history (96,096 zone-hours); January-March set event thresholds, April-June set the main score reference, July-December form the original test (48,587 zone-hours).
* data/test_2026H1.csv.gz: six additional observed test months, January-June 2026, 47,773 zone-hours, 2,571 tail events. These records did not enter the original model or policy selection.
* Each settlement identifier is (zone, timestamp, occurrence); timestamp is local delivery time, occurrence distinguishes the repeated autumn hour. issue_date is the load forecast issue date, strictly before the delivery day. load_forecast is in MW; day_ahead_price, real_time_price, da_rt_spread (real time minus day ahead), tail_threshold and negative_excess are in USD/MWh. lower_tail_event indicates spread at or below the zonal threshold. negative_excess is max(threshold minus spread, 0). Labels and realized prices are evaluation outcomes; historical scores use lagged observations.
* source_archives.csv gives official links and SHA-256 for the 54 monthly source ZIPs. For an optional rebuild of the new panel, download the 18 Jan-Jun 2026 ZIPs plus December 2025 isolf and save as nyiso_FAMILY_YYYYMM.zip in a local directory. Run python extend_nyiso_inputs.py RAW_DIRECTORY --out test_rebuilt.csv.gz. The original 2025 preparation routines are in prepare_public_data.py.

## Comparisons

Within each zone and delivery hour the historical score uses the preceding 60 observations, and local frequency uses the preceding 30. The event thresholds, main reference, 0.20 weight, 30% capacity, 0.075 core margin and 50% candidate pool remain fixed. June-only normalization is a separate sensitivity contrast. The two evaluation halves are reported separately; a zone-month is an allocation cohort, not an independent calendar replicate.

The program verifies both score references against the archived counts and captured excess for every zone-month. Outputs: zone_month.csv, monthly.csv, periods.csv (with paired 95% calendar-month bootstrap intervals, 20,000 draws), and test_membership.csv.gz (base and adjusted alert flags for all new test intervals). January's deep-tail flag uses the first percentile of January-March 2025 zonal spreads for descriptive attribution; it is not an input to either allocation rule. Reading two alert flags gives the admissions and removals. The transferred Zhejiang source-score series is outside this extension.

BSD-3-Clause covers original project code only. Market data remain subject to NYISO terms; see THIRD_PARTY_NOTICES.md.
