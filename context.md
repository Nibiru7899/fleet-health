# Fleet Health: project context

## Goal
Answer: if the workshop can take only K trucks, which ones should it service, and why?

End-to-end ML system with MLOps, built by one student for a placement interview
(Tata Technologies). About 6 weeks at roughly 15 hours a week.

## Data
SCANIA Component X, version 3. Licence CC BY 4.0 (credit the authors).
- Download: https://researchdata.se/en/catalogue/dataset/2024-34
- DOI: https://doi.org/10.5878/bnh5-ka77
- Paper: https://arxiv.org/html/2401.15199v2

Files:
- train_operational_readouts.csv (about 1.14 GiB), train_tte.csv, train_specifications.csv
- validation_operational_readouts.csv, validation_labels.csv, validation_specifications.csv
- test_operational_readouts.csv, test_labels.csv, test_specifications.csv

Facts:
- Vehicles: train 23,550 (2,272 repaired), validation 5,046, test 5,045.
- Readouts have `vehicle_id`, `time_step` and 14 anonymised variables
  (6 histograms, 8 counters). Columns are named like `167_0`.
- Specifications: 8 categorical features, `Spec_0` to `Spec_7`.
- `train_tte.csv` has `length_of_study_time_step` and `in_study_repair`.
- Validation and test give one class per vehicle, for its last readout.
- Time unit is not stated. Readouts are irregular, counters can reset,
  values are partly perturbed, and some values are missing (under 1% per feature).

Check the real column headers before writing code that depends on them.

## Classes (time left before failure, in time steps)
| Class | Time left |
|---|---|
| 0 | more than 48 |
| 1 | more than 24, up to 48 |
| 2 | more than 12, up to 24 |
| 3 | more than 6, up to 12 |
| 4 | 0 to 6 |

Exact boundary handling is this project's convention.

## Building training labels
- Time left = `length_of_study_time_step` - `time_step`.
- Repaired vehicle: convert time left to a class.
- Not repaired: label class 0 only if time left is more than 48. Otherwise the
  outcome is unknown, so drop the readout from classification.

## Cost matrix (rows = actual, columns = predicted)
| | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 0 | 0 | 7 | 8 | 9 | 10 |
| 1 | 200 | 0 | 7 | 8 | 9 |
| 2 | 300 | 200 | 0 | 7 | 8 |
| 3 | 400 | 300 | 200 | 0 | 7 |
| 4 | 500 | 400 | 300 | 200 | 0 |

Predict the class with the lowest expected cost, using calibrated probabilities.

## Models, in order
1. Always predict class 0 (the floor).
2. Logistic regression on the latest readout.
3. LightGBM with change rates and histogram shares.
4. Random survival forest (one readout per vehicle, target = time left and repaired or not).
   With survival curve S: p0 = S(48), p1 = S(24) - S(48), p2 = S(12) - S(24),
   p3 = S(6) - S(12), p4 = 1 - S(6).

## Scheduler
Rank trucks by expected cost avoided and take the top K (try K = 50, 100, 250).
With equal job lengths this is only a ranking. Use an OR-Tools knapsack only if
job hours differ. Compare against random choice, highest time step and logistic
regression. K, costs and job hours are assumptions, not Scania figures.

## Stack
DuckDB and Parquet, Pandera, scikit-learn, LightGBM, scikit-survival, MLflow
(model aliases: champion, challenger), FastAPI, Streamlit, Prefect, Evidently,
Docker Compose, GitHub Actions, pytest.

## Layout
```
data/            raw and processed files (never committed)
notebooks/       exploration only
src/             ingest.py, checks.py, features.py, labels.py, train.py,
                 evaluate.py, schedule.py, api.py
dashboard/app.py
flows/           Prefect pipelines
tests/
docker-compose.yml
.github/workflows/ci.yml
README.md
```

## Five parts
1. Data and labels (week 1). Done when: it is clear why some readouts have no usable label,
   and a leakage test passes.
2. Models and cost (week 2). Done when: a validation table shows each model's total cost.
3. Survival model and scheduler (week 3). Done when: a validation table shows failures
   caught at each K.
4. Serving and packaging (week 4): API, dashboard, Docker Compose, tests, CI.
   Done when: a fresh clone, with data and a trained model, starts with one command.
5. Operations and presentation (weeks 5-6): data checks, flows, drift, rollback,
   one final test score, README, demo video.

If only 3 weeks are available: do parts 1, 2 and 4 with a simple ranking
scheduler, and claim nothing that was not built.

## Limits to state in the README
Anonymised data, unknown time unit, assumed costs and capacity, simulated live
arrival and injected drift.

## Status
- Current part: 1 done (2026-12-05). Part 2 not started.

### Part 1: decisions and results
Setup
- `.venv` with versions pinned in requirements.txt. pandas pinned to 2.3.3 because
  Evidently 0.7.23 does not import with pandas 3.
- Raw CSVs stay in `2024-34-3/2024-34-3/data/` (`src/config.py: RAW_DIR`), Parquet in `data/processed/`.
- DuckDB 2.0: relations have no `fetchone()`; use `con.execute(...).fetchone()` or `.fetchall()`.

Data facts (checked in `notebooks/01_explore.py`)
- Readout rows: train 1,122,452, validation 196,227, test 198,140. Vehicle counts and
  2,272 repaired match the facts above.
- Columns: 8 counters `171_0 666_0 427_0 837_0 309_0 835_0 370_0 100_0`; 6 histograms
  `167` (10 bins), `272` (10), `291` (11), `158` (10), `459` (20), `397` (36). All DOUBLE.
- Readouts per train vehicle: min 5, median 43, max 303. Validation/test: min 1, median 34.
- time_step 0 to 507.4, no duplicate (vehicle, time_step). Gap between readouts:
  median 4.4, 95th pct 12.2, max 387.8.
- Missing: worst columns are the `291_*` bins at 0.86% of rows.
- Counters never decrease between consecutive train readouts (0 resets found), despite the
  paper mentioning resets. Re-check on validation/test before relying on it.
- Last readout is always before the study end (time left at last readout >= 0.2), so
  time left is never negative.
- Validation labels: class 0 97.30%, 1 0.32%, 2 0.28%, 3 0.59%, 4 1.51% (5,046 vehicles).

Labels (`src/labels.py`)
- Boundaries: class 4 is 0 <= t <= 6, class 3 is 6 < t <= 12, class 2 is 12 < t <= 24,
  class 1 is 24 < t <= 48, class 0 is t > 48. A value on an edge goes to the more urgent class.
- Kept 919,315 readouts, dropped 203,137 (18.1%). Kept classes: 0 97.20%, 1 1.36%,
  2 0.67%, 3 0.35%, 4 0.42%. 2,000 of 2,272 repaired vehicles have a class 4 readout.
- Why readouts are dropped: a truck that was not repaired was only watched until the study
  ended. If a readout is 48 steps or less before that end, the truck might have failed just
  after the study stopped (classes 1-4) or kept running (class 0). We cannot tell, so the
  label is unknown (right-censored). Calling it class 0 would teach the model that trucks
  near the end are healthy. The survival model in part 3 can use these readouts, because
  it handles censoring directly.

Features and tests
- `src/features.py`: `add_history_features` (dt, n_readouts, counter change rates), past-only.
- `pytest -q`: 16 passed. Label boundaries, censoring, no future data in features,
  no vehicle in two splits, every vehicle has exactly one tte/label row.
