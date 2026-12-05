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
- Current part: all 5 parts built (2026-12-05), awaiting review. Test set scored once.
- `docker compose up --build -d` verified (2026-12-05): image 2.4 GB, api healthy, dashboard
  reaches the api and shows the ranking (checked in the browser).
- UI redesigned (2026-12-05): React 19 + Vite + TypeScript app in `web/` ("workshop control board":
  ranked board cut by a capacity line at K, evidence section, method). The API serves `web/dist` at `/`
  plus a new `/summary` (from `python -m src.summary`, also run by the Prefect train flow). The Dockerfile
  builds the UI in a node stage; compose is now one service (board at :8000). Checked in the browser at
  desktop, 375 px and a narrow pane. The Streamlit `dashboard/app.py` is kept for local use only.
- `pytest -q`: 40 passed (new: /summary shape, UI served).
- Review (2026-12-05): labels, past-only features, vehicle splits, validation-only choices and the
  test-once guard checked; single-truck scoring matches fleet scoring (spec categories are remapped by
  LightGBM). Fixed: "why" reasons now use contribution to class k minus class 0 (softmax), weighted by
  the truck's failure-class mix (scores unchanged, reasons changed). Clarified everywhere that -31.7%
  means servicing all 1,539 flagged trucks; at K=50/100/250 fleet cost falls 4.5/8.0/12.7%.
  Finding stated in README: uncalibrated no-age LightGBM scored 34,166 on validation (better than the
  calibrated champion 35,304); not acted on because the test set was already scored.
- Cost sensitivity (`src/sensitivity.py`, validation only, champion probabilities fixed; reports/cost_sensitivity.md):
  false-alarm cost 7 / 25 / 50 / 100 / 200 -> saving if all flagged 38.5 / 16.7 / 5.6 / -1.5 / -3.1%;
  top 100 always holds 13 failing trucks up to 50 (ranking robust, value not). Break-even risk (F+3)/(503+F).
  `cost_matrix(false_alarm)` added to src/evaluate.py; tests added (42 pass).
- Project notes for learning and interviews: docs/notes.html (self-contained, checked at desktop and 375 px).
- Planner settings (2026-12-05): `cost_matrix(false_alarm, breakdown)` (breakdown scales the "too late" cells by
  B/500), `break_even_risk` moved to src/evaluate.py, `plan_fleet` in src/schedule.py (never picks trucks with
  cost avoided <= 0; trucks or hours via knapsack), `GET /plan` in the API (outcome on the simulated fleet).
  Board: "Your workshop's numbers" panel (visit cost, breakdown cost, trucks or hours, job hours), verdict with
  break-even risk, settings in the URL. Defaults reproduce earlier numbers (13 caught at 100, -9.1%); visit 100 ->
  only 51 trucks worth it (matches reports/cost_sensitivity.md). pytest: 47 passed. Checked in the browser (desktop, 375 px).
- Repo: https://github.com/Nibiru7899/fleet-health (public, branch main). First CI run passed
  (test, web, docker jobs); only GitHub's Node 20 deprecation notices for the v4/v5 actions.
- Not done: demo video.

### Part 5: decisions and results
- Data checks (`src/checks.py`, Pandera): strict columns, sensors >= 0, unique (vehicle, time_step),
  max 2% missing per sensor, labels 0-4, specs `Cat<n>`. All three splits pass (about 5 s).
- Registry (`src/registry.py`): model "fleet-health" in `mlflow.db`. v1 lightgbm_no_age = champion,
  v4 rsf_survival = challenger (v2, v3 are identical retrains from the pipeline run). A new candidate
  is promoted only if its validation cost is strictly lower; rollback moves "champion" back to the
  version recorded in the tag `previous_champion_version`. `export_champion` writes
  `models/champion.joblib`, which the API loads.
- Prefect (`flows/pipeline.py`): `train` flow ran end to end (ingest, checks, train, survival,
  registry, snapshot) and reproduced the same validation costs. `monitor` flow runs the drift checks.
  A one-off "database is locked" log appeared on the first Prefect run, not seen again.
- Drift (`src/drift.py`, Evidently DataDriftPreset, 20 top champion features, 2,000 rows per side):
  train vs validation 7/20 drifted (real: the age shift); validation half A vs half B 0/20
  (simulated arrivals); half B with x1.5 injected on 10 features 9/20, alert (simulated).
- Final test (`src/final_test.py`, refuses to run twice; reports/test_result.md), 5,045 vehicles,
  142 in classes 1-4: floor 56,100; champion 38,333 (-31.7%), recall 1-4 62.7%, 1,450 false alarms;
  challenger 38,390, recall 71.8%, 2,134 false alarms. Failures caught, champion vs random:
  K=50 7 vs 1.3, K=100 13 vs 2.9, K=250 25 vs 7.2.
- Validation was optimistic as expected: champion -38.5% vs floor on validation, -31.7% on test.

### Part 4: decisions and results
- `src/predict.py` scores raw readouts (features, probabilities with risk factor, decision,
  cost avoided, reasons). Reasons: LightGBM `pred_contrib` towards classes 1-4; survival forest:
  features furthest from the training median (where the truck is unusual).
- `src/api.py` (FastAPI): `/health`, `POST /predict` (raw readouts + specs), `GET /schedule?k=`.
  Fleet snapshot = validation vehicles at last readout (simulated fleet), `data/processed/fleet_scores.parquet`.
- `dashboard/app.py` (Streamlit) calls the API; checked in the browser: K slider, ranked table,
  chart, single-truck view.
- Docker: one image (python:3.12-slim + libgomp1), compose runs api + dashboard, mounts `models/` and
  `data/processed/` read-only. CI: pytest (data-dependent tests skip) + image build.
- `httpx` added to requirements.txt (already installed as a dependency; the dashboard uses it directly).

### Part 3: decisions and results (reports/part3_rsf.md, reports/part3_schedule.md)
- Correction to the Part 2 finding below: Kaplan-Meier (which handles censoring) shows that in
  train, risk really rises with age: P(fail within 48) 0.8% at time_step < 100, 3.2% at 100-150,
  4.6% at 150-200, 5.6% at 200-250, 8.7% above 250. In validation the oldest vehicles
  (time_step > 250) fail only 1.0% of the time. So the problem is that the age pattern does not
  transfer from train to validation, not (only) the dropped censored readouts. The survival
  forest, which keeps censored trucks, also over-predicted (7.8% vs 2.7%) when given age features.
- Decision: `lightgbm_no_age` drops time_step, n_readouts and the 105 raw cumulative sensors
  (keeps rates, shares, dt, specs). Validation cost 36,628 with no tuning (vs 42,036 with age),
  risk factor chosen on validation 0.819 -> 35,304. Its probabilities transfer much better.
- Random survival forest: one random readout per train vehicle (23,550, censored included),
  top 40 no-age LightGBM features, 300 trees, min leaf 30. Times above 49 censored at 49
  (we only need S up to 48): file 14 MB instead of 1.4 GB. Validation 38,482 raw, 37,237 with
  risk x0.905. (Before horizon censoring it scored 35,128 but could not be served at 1.4 GB;
  not re-tuned, to avoid fitting validation.)
- Champion chosen by lowest validation cost: LightGBM no age (35,304); challenger: forest.
- Scheduler (`src/schedule.py`): cost avoided = E[cost | predict 0] - min over j=1..4 E[cost | j];
  top K. Validation failures caught (of 136): K=50 random 1.4, oldest-first 1, logreg 3,
  LightGBM no age 8, forest 7; K=100 2.6 / 1 / 3 / 13 / 15; K=250 6.9 / 2 / 9 / 29 / 30.
  Oldest-first is worse than random (same age finding).
- Knapsack (OR-Tools CP-SAT) with simulated job hours 4/8/12 and 800 hours: 181 trucks, 16 caught,
  vs 99 trucks, 13 caught when ranking until hours run out.

### Part 2: decisions and results (full table: reports/part2_validation.md)
Setup (`src/train.py`, `src/evaluate.py`, `src/features.py`)
- Train vehicles split 80/20 by vehicle (repaired share kept equal): 80% fit, 20% (4,709 vehicles)
  for LightGBM early stopping and calibration. Validation is only scored. Test not touched.
- Fit sample: all class 1-4 readouts + a random 20% of class 0 readouts with weight 5 (163,910 rows).
- Calibration: sigmoid per class (`CalibratedClassifierCV(FrozenEstimator(...))`), calibration
  rows weighted 1/(readouts of the vehicle) so each vehicle counts once, like validation.
- Prediction: class with the lowest expected cost (`proba @ COST`). With these costs a ~2% failure
  risk is already enough to flag a truck, because a miss costs 200-500 and a false alarm 7-10.
- Models: floor; logistic regression on the latest readout (time_step + 105 raw sensors, log1p,
  median impute, scale); LightGBM on 334 features (raw, dt, n_readouts, counter rates over 1 / 5 /
  all readouts, histogram shares overall and over the last 5 readouts, specs). Seed 42.
  MLflow runs in experiment `part2-models`, store `mlflow.db` (`mlflow ui --backend-store-uri sqlite:///mlflow.db`).

Validation results (5,046 vehicles, 136 in classes 1-4; costs are assumptions)
| model | decision | total cost | recall 1-4 | false alarms |
|---|---|---|---|---|
| floor | always 0 | 57,400 | 0% | 0 |
| logreg, calibrated | min expected cost | 48,198 | 75.7% | 2,921 |
| LightGBM, raw | min expected cost | 40,104 | 86.8% | 3,171 |
| LightGBM, calibrated | min expected cost | 42,036 | 94.9% | 3,797 |
| LightGBM, calibrated | min expected cost, risk x0.30 chosen on validation | 39,165 | 59.6% | 1,438 |
- Argmax predicts almost only class 0 for every model (cost close to the floor): this is why
  the cost-based decision matters.
- Ranking of "any failure" (1 - p0) on validation: AUC logreg 0.625, LightGBM 0.703.
- Champion for now: LightGBM, calibrated, risk factor 0.30. The 39,165 is optimistic because the
  factor was chosen on the same validation set. The honest number comes from test in part 5.

Key finding: training labels overstate risk late in a vehicle's life
(Explanation below was revised in Part 3: the age pattern itself differs between train and validation.)
- On held-out train vehicles the calibrated LightGBM is well calibrated (mean predicted risk 2.7%,
  actual 2.7%). On validation it predicts 8.7% mean risk, actual 2.7%.
- Validation is scored at each vehicle's last readout (mean time_step 191; average train readout 102).
- Cause: dropping censored readouts removes the last 48 steps of every non-repaired truck, so
  among old readouts the repaired trucks are over-represented (last labelled train readout:
  9.6% in classes 1-4). The model learns "old = risky".
- The validation-chosen factor (0.30) matches the size of that gap (2.7 / 8.7 = 0.31).
- Proper fixes to try: the survival model in part 3 (handles censoring directly), or weighting
  training readouts by the inverse probability of not being censored.

Open
- Classes 1 and 2 are almost never predicted exactly (recall 0-21%); most failures are flagged as
  class 4. Fine for the scheduler (it ranks by risk), weak for exact class.
- No hyperparameter search yet; LightGBM settings are reasonable defaults.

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
