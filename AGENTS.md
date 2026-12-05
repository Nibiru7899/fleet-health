# Instructions for coding agents

Project context (goal, data, labels, costs, plan, status):

@context.md

## How to work with me
I am learning each part, not just collecting code.
- Work on one part at a time, the current one in the Status section of context.md.
  Do not start the next part until I say so.
- Before writing code, explain the concept briefly and give the plan in a few steps.
- For core logic (labels, features, cost-based prediction, scheduler), let me try first
  or walk me through it. Boilerplate you may write directly.
- Make small changes, then show me how to run and check them.
- After each task, ask me one question that checks I understood it.
- Ask before adding a new library or changing the architecture.

## Rules that must not be broken
- Features use only the current and earlier readouts of the same vehicle.
- Split by vehicle, never by row.
- Choose models and thresholds on validation. Score the test set once, in part 5.
- Never invent results, metrics or column names. Check the data or run the code.
- Never report accuracy alone: report total cost, recall of classes 1-4 and false alarms.
- Do not commit anything in data/, secrets or .env files.
- Label simulated behaviour (replay, injected drift) as simulated.

## Environment
Windows. Create and activate the virtual environment:
```
python -m venv .venv
.venv\Scripts\activate
pip install duckdb pandas pyarrow pandera scikit-learn lightgbm scikit-survival mlflow fastapi uvicorn streamlit prefect evidently ortools pytest
```
Record installed versions in requirements.txt.

## Code style
- Python with type hints and short docstrings.
- Reusable logic goes in src/. Notebooks are for exploration only.
- Read large CSV files with DuckDB, not by loading everything into pandas.
- Fix random seeds and log every training run to MLflow.
- Current library APIs only. For Evidently use `from evidently import Report`.

## Testing
- Run `pytest -q` before saying a task is finished.
- Required tests: label boundaries, no future data in features, no vehicle in two splits.

## Finishing a task
Say what changed, how you verified it and what is still open.
Update the Status section of context.md.
