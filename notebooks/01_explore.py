# %% [markdown]
# # 01 Explore the SCANIA Component X data
# Exploration only. Cells are marked with `# %%` so VS Code can run them one at a time,
# or run the whole file:  python notebooks/01_explore.py
# Reads the Parquet files written by `python -m src.ingest`.

# %%
import duckdb

from src.config import PROCESSED_DIR

P = PROCESSED_DIR.as_posix()
con = duckdb.connect()
COUNTERS = ["171_0", "666_0", "427_0", "837_0", "309_0", "835_0", "370_0", "100_0"]


def q(sql: str):
    """Run SQL and return a pandas DataFrame."""
    return con.execute(sql).df()


# %% [markdown]
# ## 1. Readouts per vehicle

# %%
for split in ("train", "validation", "test"):
    print(split)
    print(q(f"""
        SELECT min(n) AS min, quantile_cont(n, 0.5) AS median, avg(n) AS mean, max(n) AS max
        FROM (SELECT vehicle_id, count(*) AS n FROM '{P}/{split}_operational_readouts.parquet'
              GROUP BY vehicle_id)
    """).round(1).to_string(index=False))

# %% [markdown]
# ## 2. time_step: range, duplicates and gaps between consecutive readouts

# %%
print(q(f"""
    SELECT min(time_step) AS min_t, max(time_step) AS max_t,
           count(*) - count(DISTINCT (vehicle_id, time_step)) AS duplicate_rows
    FROM '{P}/train_operational_readouts.parquet'
""").to_string(index=False))
print(q(f"""
    WITH g AS (
        SELECT time_step - lag(time_step) OVER (PARTITION BY vehicle_id ORDER BY time_step) AS gap
        FROM '{P}/train_operational_readouts.parquet')
    SELECT min(gap) AS min_gap, quantile_cont(gap, 0.5) AS median_gap,
           quantile_cont(gap, 0.95) AS p95_gap, max(gap) AS max_gap
    FROM g WHERE gap IS NOT NULL
""").round(2).to_string(index=False))

# %% [markdown]
# ## 3. Missing values: the 5 worst columns (share of rows)

# %%
cols = q(f"DESCRIBE SELECT * FROM '{P}/train_operational_readouts.parquet'").column_name.tolist()
sensor_cols = [c for c in cols if c not in ("vehicle_id", "time_step")]
expr = ", ".join(f'avg(CASE WHEN "{c}" IS NULL THEN 1 ELSE 0 END) AS "{c}"' for c in sensor_cols)
missing = q(f"SELECT {expr} FROM '{P}/train_operational_readouts.parquet'").T[0]
print(missing.sort_values(ascending=False).head(5).round(4).to_string())

# %% [markdown]
# ## 4. Counter resets: share of consecutive readouts where a counter goes down

# %%
expr = ", ".join(
    f'avg(CASE WHEN "{c}" < lag_{i} THEN 1.0 ELSE 0.0 END) AS "{c}"' for i, c in enumerate(COUNTERS)
)
lags = ", ".join(
    f'lag("{c}") OVER (PARTITION BY vehicle_id ORDER BY time_step) AS lag_{i}'
    for i, c in enumerate(COUNTERS)
)
print(q(f"""
    SELECT {expr} FROM (SELECT *, {lags} FROM '{P}/train_operational_readouts.parquet')
    WHERE lag_0 IS NOT NULL
""").T.round(4).to_string(header=False))

# %% [markdown]
# ## 5. Study length by repair status, and is the last readout before the study end?

# %%
print(q(f"""
    SELECT in_study_repair, count(*) AS vehicles,
           round(min(length_of_study_time_step), 1) AS min_len,
           round(quantile_cont(length_of_study_time_step, 0.5), 1) AS median_len,
           round(max(length_of_study_time_step), 1) AS max_len
    FROM '{P}/train_tte.parquet' GROUP BY 1 ORDER BY 1
""").to_string(index=False))
print(q(f"""
    SELECT t.in_study_repair,
           round(min(t.length_of_study_time_step - r.last_t), 2) AS min_time_left_at_last,
           round(quantile_cont(t.length_of_study_time_step - r.last_t, 0.5), 2) AS median,
           sum(CASE WHEN t.length_of_study_time_step < r.last_t THEN 1 ELSE 0 END) AS negative
    FROM '{P}/train_tte.parquet' t
    JOIN (SELECT vehicle_id, max(time_step) AS last_t
          FROM '{P}/train_operational_readouts.parquet' GROUP BY 1) r USING (vehicle_id)
    GROUP BY 1 ORDER BY 1
""").to_string(index=False))

# %% [markdown]
# ## 6. Class balance in validation and test labels

# %%
for split in ("validation", "test"):
    print(split)
    print(q(f"""
        SELECT class_label, count(*) AS vehicles, round(100.0 * count(*) / sum(count(*)) OVER (), 2) AS pct
        FROM '{P}/{split}_labels.parquet' GROUP BY 1 ORDER BY 1
    """).to_string(index=False))
