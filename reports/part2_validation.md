# Part 2: validation results

Validation set: 5,046 vehicles, scored at each vehicle's last readout. Costs are this project's assumptions (context.md). Recall and accuracy in %.
Calibrated probabilities except where the model name ends in `(raw)`.

| model | decision | total_cost | recall_1to4 | caught_1to4 | n_1to4 | false_alarms | recall_c1 | recall_c2 | recall_c3 | recall_c4 | accuracy | log_loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| floor | always 0 | 57400 | 0.0 | 0 | 136 | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 97.3 | nan |
| logreg_latest (raw) | argmax | 57400 | 0.0 | 0 | 136 | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 97.3 | 0.1801 |
| logreg_latest (raw) | min expected cost | 44407 | 55.1 | 75 | 136 | 1749 | 0.0 | 0.0 | 6.7 | 50.0 | 63.4 | 0.1801 |
| logreg_latest | argmax | 57400 | 0.0 | 0 | 136 | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 97.3 | 0.1846 |
| logreg_latest | min expected cost | 48198 | 75.7 | 103 | 136 | 2921 | 0.0 | 7.1 | 13.3 | 50.0 | 40.3 | 0.1846 |
| logreg_latest | min expected cost, risk x0.819 (chosen on validation) | 47310 | 67.6 | 92 | 136 | 2395 | 0.0 | 21.4 | 13.3 | 42.1 | 50.6 | 0.182 |
| lightgbm_history (raw) | argmax | 55296 | 3.7 | 5 | 136 | 9 | 0.0 | 0.0 | 0.0 | 5.3 | 97.2 | 0.2042 |
| lightgbm_history (raw) | min expected cost | 40104 | 86.8 | 118 | 136 | 3171 | 0.0 | 0.0 | 6.7 | 84.2 | 35.8 | 0.2042 |
| lightgbm_history | argmax | 57259 | 0.7 | 1 | 136 | 5 | 0.0 | 0.0 | 0.0 | 0.0 | 97.2 | 0.1963 |
| lightgbm_history | min expected cost | 42036 | 94.9 | 129 | 136 | 3797 | 0.0 | 7.1 | 13.3 | 88.2 | 23.5 | 0.1963 |
| lightgbm_history | min expected cost, risk x0.3017 (chosen on validation) | 39165 | 59.6 | 81 | 136 | 1438 | 0.0 | 0.0 | 10.0 | 52.6 | 69.7 | 0.164 |

## Confusion matrix: logreg_latest (calibrated, min expected cost)

| index | pred_0 | pred_1 | pred_2 | pred_3 | pred_4 |
|---|---|---|---|---|---|
| actual_0 | 1989 | 0 | 413 | 740 | 1768 |
| actual_1 | 3 | 0 | 4 | 2 | 7 |
| actual_2 | 3 | 0 | 1 | 3 | 7 |
| actual_3 | 10 | 0 | 6 | 4 | 10 |
| actual_4 | 17 | 0 | 9 | 12 | 38 |

## Confusion matrix: logreg_latest, risk x0.819 (calibrated, min expected cost)

| index | pred_0 | pred_1 | pred_2 | pred_3 | pred_4 |
|---|---|---|---|---|---|
| actual_0 | 2515 | 0 | 355 | 655 | 1385 |
| actual_1 | 4 | 0 | 3 | 2 | 7 |
| actual_2 | 4 | 0 | 3 | 1 | 6 |
| actual_3 | 12 | 0 | 4 | 4 | 10 |
| actual_4 | 24 | 0 | 9 | 11 | 32 |

## Confusion matrix: lightgbm_history (calibrated, min expected cost)

| index | pred_0 | pred_1 | pred_2 | pred_3 | pred_4 |
|---|---|---|---|---|---|
| actual_0 | 1113 | 4 | 61 | 499 | 3233 |
| actual_1 | 0 | 0 | 0 | 2 | 14 |
| actual_2 | 1 | 0 | 1 | 0 | 12 |
| actual_3 | 3 | 0 | 0 | 4 | 23 |
| actual_4 | 3 | 0 | 1 | 5 | 67 |

## Confusion matrix: lightgbm_history, risk x0.3017 (calibrated, min expected cost)

| index | pred_0 | pred_1 | pred_2 | pred_3 | pred_4 |
|---|---|---|---|---|---|
| actual_0 | 3472 | 1 | 33 | 241 | 1163 |
| actual_1 | 8 | 0 | 0 | 1 | 7 |
| actual_2 | 7 | 0 | 0 | 2 | 5 |
| actual_3 | 16 | 0 | 1 | 3 | 10 |
| actual_4 | 24 | 0 | 2 | 10 | 40 |
