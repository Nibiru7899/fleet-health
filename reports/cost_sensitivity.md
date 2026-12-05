# Cost sensitivity (validation)

Model: lightgbm_no_age v1 (champion), probabilities fixed, risk factor chosen under the base costs. Validation: 5,046 vehicles. Only the cost of servicing a healthy truck changes (row 0 of the matrix becomes F, F+1, F+2, F+3); misses still cost 200-500. Each scenario is decided and scored with its own matrix. Costs are assumptions.

| false_alarm_cost | break_even_risk_pct | floor_cost | total_cost | saving_pct | flagged | recall_1to4_pct | false_alarms | serviced_at_50 | caught_at_50 | saving_at_50_pct | serviced_at_100 | caught_at_100 | saving_at_100_pct | serviced_at_250 | caught_at_250 | saving_at_250_pct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 7 | 2.0 | 57400 | 35304 | 38.5 | 1797 | 69.1 | 1703 | 50 | 8 | 5.5 | 100 | 13 | 9.1 | 250 | 29 | 18.7 |
| 25 | 5.3 | 57400 | 47788 | 16.7 | 364 | 30.9 | 322 | 50 | 8 | 4.2 | 100 | 13 | 6.4 | 250 | 29 | 11.8 |
| 50 | 9.6 | 57400 | 54210 | 5.6 | 142 | 16.2 | 120 | 50 | 8 | 2.4 | 100 | 13 | 2.6 | 142 | 22 | 5.6 |
| 100 | 17.1 | 57400 | 58244 | -1.5 | 51 | 5.9 | 43 | 50 | 8 | -1.3 | 51 | 8 | -1.5 | 51 | 8 | -1.5 |
| 200 | 28.9 | 57400 | 59160 | -3.1 | 21 | 2.9 | 17 | 21 | 4 | -3.1 | 21 | 4 | -3.1 | 21 | 4 | -3.1 |

break_even_risk_pct: failure risk above which servicing a truck that would fail within 6 steps pays off.
saving_pct: total cost below doing nothing when every flagged truck is serviced. At capacity K the workshop takes the top K but skips trucks whose expected cost avoided is negative (serviced_at_K).
