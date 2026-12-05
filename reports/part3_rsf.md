# Random survival forest, validation

One random readout per train vehicle (23,550 vehicles, censored ones included, times above 49 censored at 49), top 40 no-age LightGBM features. Mean predicted P(fail within 48) on validation 0.0433, actual 0.0270.

| decision | total_cost | recall_1to4 | caught_1to4 | n_1to4 | false_alarms | accuracy | recall_c1 | recall_c2 | recall_c3 | recall_c4 |
|---|---|---|---|---|---|---|---|---|---|---|
| min expected cost | 38482.0 | 0.8235 | 112 | 136 | 2496 | 0.4885 | 0.0 | 0.0 | 0.1 | 0.6316 |
| min expected cost, risk x0.905 (chosen on validation) | 37237.0 | 0.7868 | 107 | 136 | 2243 | 0.539 | 0.0 | 0.0 | 0.1667 | 0.6316 |

## Confusion matrix, min expected cost (raw)

| index | pred_0 | pred_1 | pred_2 | pred_3 | pred_4 |
|---|---|---|---|---|---|
| actual_0 | 2414 | 0 | 84 | 355 | 2057 |
| actual_1 | 2 | 0 | 0 | 0 | 14 |
| actual_2 | 4 | 0 | 0 | 1 | 9 |
| actual_3 | 3 | 0 | 4 | 3 | 20 |
| actual_4 | 15 | 0 | 0 | 13 | 48 |
