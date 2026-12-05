# Fleet Health

**If the workshop can take only K trucks, which ones should it service, and why?**

An end-to-end ML system on the SCANIA Component X dataset: data checks, failure-class models
chosen by cost, a survival model, a scheduler that picks the K trucks with the most expected
cost avoided, an API, a web board (React), a model registry with rollback, pipelines, and drift monitoring.

## Results

**Test set, scored once** (5,045 vehicles, 142 in classes 1-4; models, risk factors and K fixed on validation
beforehand; costs are assumptions). Full table: [reports/test_result.md](reports/test_result.md).

| Model | Total cost | Recall 1-4 | False alarms |
|---|---|---|---|
| Floor (always class 0) | 56,100 | 0% | 0 |
| **Champion**: LightGBM, no age features | **38,333** (-31.7%) | 62.7% | 1,450 |
| Challenger: random survival forest, no age | 38,390 | 71.8% | 2,134 |

| K trucks serviced | Random (mean of 200) | Champion | Challenger |
|---|---|---|---|
| 50 | 1.3 failures caught | 7 | 8 |
| 100 | 2.9 | 13 | 11 |
| 250 | 7.2 | 25 (17.6% of failing trucks) | 19 |

**Read the -31.7% carefully.** It is what happens if the workshop services *every* truck the champion flags:
1,539 trucks (89 failing + 1,450 false alarms), 31% of the fleet. That pays off only because a false alarm is
assumed to cost 7-10 against 200-500 for a miss. A workshop limited to K trucks saves less: total fleet cost
falls 4.5% at K=50 (53,553), 8.0% at K=100 (51,614) and 12.7% at K=250 (48,951). At K=100 the list holds 13
failing trucks against 2.9 for a random pick (4.5x); across K=50-250 the lift is 3.5x to 5.4x.

Validation (5,046 vehicles, 136 in classes 1-4; used to choose models and decisions):

| Model | Total cost | Recall 1-4 | False alarms |
|---|---|---|---|
| Floor (always class 0) | 57,400 | 0% | 0 |
| Logistic regression, latest readout | 48,198 | 75.7% | 2,921 |
| LightGBM, all features (with age) | 42,036 | 94.9% | 3,797 |
| LightGBM, no age features | 36,628 | 75.7% | 2,097 |
| LightGBM, no age, risk x0.819 **(champion)** | 35,304 | 69.1% | 1,703 |
| Random survival forest, no age, risk x0.905 (challenger) | 37,237 | 78.7% | 2,243 |

Risk factors were chosen on validation, so validation numbers for those rows are optimistic.
Calibration did not help on validation: the uncalibrated no-age LightGBM scored 34,166 with no tuning, lower
than the calibrated champion (35,304). The sigmoid calibration was fitted on held-out *train* vehicles, which
carry the train age pattern. This was noticed after the test set was scored, so the champion was not changed.
Full tables: [reports/part2_validation.md](reports/part2_validation.md), [reports/part3_rsf.md](reports/part3_rsf.md),
[reports/part3_schedule.md](reports/part3_schedule.md).

Failures caught among the K trucks chosen (validation):

| K | Random | Oldest first | Logistic regression | LightGBM no age | Survival forest | Perfect knowledge |
|---|---|---|---|---|---|---|
| 50 | 1.4 | 1 | 3 | 8 | 7 | 50 |
| 100 | 2.6 | 1 | 3 | 13 | 15 | 100 |
| 250 | 6.9 | 2 | 9 | 29 | 30 | 136 |

## Plan with your own numbers

The board at http://localhost:8000 is a planning tool, not only a ranking. A planner enters:

- **what a visit that was not needed costs** and **what a breakdown costs** (the defaults 7 and 500 are this
  project's assumptions);
- **capacity** as a number of trucks, or as **workshop hours** with the length of an early-warning check and of a
  near-failure repair (then a CP-SAT knapsack picks the trucks).

Every rank, recommended action, the capacity line and the totals are recomputed. The board also says the
**break-even risk** ("call a truck in once its risk of failing within 6 steps passes 2.0%"), how many trucks are
worth servicing at those prices, and warns when fewer trucks are worth it than there are slots. Settings live in the
address bar, so a plan can be bookmarked or sent (e.g. `/?visit=25&by=hours&hours=600`). The API behind it is
`GET /plan?visit_cost=&breakdown_cost=&k=` or `&hours=&hours_early=&hours_late=`; the outcome it reports is on the
simulated fleet (validation trucks with known outcomes).

## Cost sensitivity (validation)

All results assume a false alarm costs 7-10. `python -m src.sensitivity` keeps the champion's validation
probabilities fixed and raises that price ([reports/cost_sensitivity.md](reports/cost_sensitivity.md)):

| False alarm cost | Break-even risk | Flagged | Recall 1-4 | Saving, all flagged | Failing in top 100 | Saving, top 100 |
|---|---|---|---|---|---|---|
| 7 (base) | 2.0% | 1,797 | 69.1% | 38.5% | 13 | 9.1% |
| 25 | 5.3% | 364 | 30.9% | 16.7% | 13 | 6.4% |
| 50 | 9.6% | 142 | 16.2% | 5.6% | 13 | 2.6% |
| 100 | 17.1% | 51 | 5.9% | -1.5% | 8 (51 serviced) | -1.5% |
| 200 | 28.9% | 21 | 2.9% | -3.1% | 4 (21 serviced) | -3.1% |

The ranking is robust (the same 13 failing trucks in the top 100 up to a price of 50); the money saved is not.
The system pays while a false alarm costs up to about a tenth of a missed imminent failure.

**Full project notes** (workflows, every decision, results, interview questions): open
[docs/notes.html](docs/notes.html) in a browser.

## What I learned (the interesting parts)

1. **Accuracy is useless here.** 97.3% of validation trucks are class 0, so "always 0" is 97.3% accurate and
   costs 57,400. Picking the most likely class also predicts almost only class 0. Predicting the class with
   the **lowest expected cost** (probabilities x cost matrix) is what makes the models useful: a miss costs
   200-500 and a false alarm 7-10, so a ~2% failure risk is already worth acting on.
2. **Censored readouts have no label.** A truck that was not repaired was only watched until the study ended.
   Within 48 steps of that end we cannot know whether it failed just after, so those readouts (18.1%) are
   dropped from classification. The survival model uses them instead.
3. **Age does not transfer.** In train, risk rises with age (Kaplan-Meier, which handles censoring: 0.8% at
   time_step < 100, 8.7% above 250). In validation, the oldest trucks fail only 1.0% of the time. Models with
   age features predicted ~3x too much risk on validation. Removing age features (time_step, readout count,
   raw cumulative counters and histogram bins; keeping rates and shares) cut validation cost from 42,036 to
   36,628 with no tuning. "Oldest first" is worse than random at choosing trucks. Drift monitoring flags the
   same shift (7 of 20 monitored features drift between train and validation).
4. **The scheduler is a ranking.** With equal job lengths, the best K trucks are the K with the largest expected
   cost avoided. With unequal (simulated) job hours, an OR-Tools CP-SAT knapsack fits 181 trucks into 800 hours
   and catches 16 failures, against 13 for "rank until hours run out".

## How it works

```
CSV (1.6 GB) --DuckDB--> Parquet --Pandera checks--> features (past-only) --> labels (time left -> class)
     --> logistic regression / LightGBM (calibrated) / random survival forest
     --> lowest expected cost class + expected cost avoided --> top K trucks
     --> MLflow registry (champion / challenger, rollback) --> FastAPI --> React board
Prefect: training pipeline, monitoring flow (Evidently drift)
```

| Piece | File |
|---|---|
| Ingest CSV to Parquet (DuckDB) | `src/ingest.py` |
| Data checks (Pandera) | `src/checks.py` |
| Labels and censoring | `src/labels.py` |
| Features (current and earlier readouts only) | `src/features.py` |
| Cost matrix, cost-based prediction, metrics | `src/evaluate.py` |
| Classifiers, calibration, MLflow logging | `src/train.py` |
| Random survival forest | `src/survival.py` |
| Scheduler (ranking, CP-SAT knapsack, plan under a planner's prices) | `src/schedule.py` |
| Registry: champion/challenger, promote, rollback | `src/registry.py` |
| Scoring shared by API and UI | `src/predict.py` |
| API | `src/api.py` |
| Evidence numbers for the UI | `src/summary.py` |
| Workshop board (React + Vite + TypeScript, served by the API) | `web/` |
| Older Streamlit dashboard (local only) | `dashboard/app.py` |
| Drift (Evidently) | `src/drift.py` |
| Pipelines (Prefect) | `flows/pipeline.py` |
| One-time test score | `src/final_test.py` |

Rules kept throughout: features use only the current and earlier readouts of the same vehicle (tested);
splits are by vehicle (tested); models and thresholds were chosen on validation; the test set was scored once.

## Run it

Windows, Python 3.12. Download the data (link below) and extract it so the CSVs are in
`2024-34-3/2024-34-3/data/`.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Build everything (about 5 minutes) with the Prefect pipeline:
```powershell
python -m flows.pipeline train
```
or step by step: `python -m src.ingest`, `python -m src.checks`, `python -m src.train`,
`python -m src.survival`, `python -m src.registry bootstrap`, `python -m src.predict`, `python -m src.schedule`,
`python -m src.summary`.

Start the API and the workshop board with one command (needs Docker; the image builds the UI itself):
```powershell
docker compose up --build
```
Board at http://localhost:8000, API docs at http://localhost:8000/docs.

To work on the UI without Docker: run `uvicorn src.api:app --port 8000`, then in `web/` run
`npm install` and `npm run dev` (Vite proxies the API). `npm run build` writes `web/dist`, which the API serves.

Other commands:
```powershell
pytest -q
python -m flows.pipeline monitor
python -m src.registry status
python -m src.registry rollback
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

API example: `GET /schedule?k=50` returns the 50 trucks to service with probabilities, expected cost avoided
and the top features behind each; `POST /predict` scores raw readouts of any vehicles.

## Limits

- **Anonymised data**: sensor names are codes (`171_0`), so explanations name codes, not physical parts.
- **Unknown time unit**: "time steps" are not days or hours.
- **Assumed costs and capacity**: the cost matrix, K and job hours are this project's assumptions, not Scania figures.
- **Simulated live arrival**: the validation vehicles stand in for the current fleet; there is no live feed.
- **Injected drift is simulated**: the drift alert demo scales features on purpose.
- **Weak exact classes**: classes 1 and 2 are almost never predicted exactly; failures are mostly flagged as
  class 4. Fine for ranking trucks, weak for exact timing.
- **Modest ranking power**: AUC for "fails within 48" is about 0.70 on validation. The models catch 4x more
  failures than random at K=250, but most failing trucks are still missed.
- Validation numbers marked "chosen on validation" are optimistic; the test result is the honest number.

## Data and credit

SCANIA Component X dataset, version 3, licence CC BY 4.0. Authors and citation as listed at the DOI below.
Download: https://researchdata.se/en/catalogue/dataset/2024-34 · DOI: https://doi.org/10.5878/bnh5-ka77 ·
Paper: https://arxiv.org/html/2401.15199v2. This project is not affiliated with Scania.
