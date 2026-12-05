# Final test result (scored once)

Date: 2026-12-05. Test set: 5,045 vehicles, 142 in classes 1-4 (60 in class 4), scored at each vehicle's last readout. Models, risk factors and K were fixed on validation before this run. Costs are this project's assumptions.

| model | risk_factor | total_cost | recall_1to4 | caught_1to4 | n_1to4 | false_alarms | recall_c1 | recall_c2 | recall_c3 | recall_c4 | accuracy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| floor (always 0) | nan | 56100 | 0.0 | 0 | 142 | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 97.2 |
| lightgbm_no_age (v1, champion) | 0.819 | 38333 | 62.7 | 89 | 142 | 1450 | 0.0 | 0.0 | 9.8 | 41.7 | 69.0 |
| rsf_survival (v4, challenger) | 0.905 | 38390 | 71.8 | 102 | 142 | 2134 | 0.0 | 0.0 | 14.6 | 63.3 | 55.8 |

## Failures caught at each K (test)

| K | method | caught_1to4 | share_of_1to4_caught_% | caught_c4 | fleet_cost |
|---|---|---|---|---|---|
| 50 | lightgbm_no_age (v1, champion) | 7.0 | 4.9 | 4.0 | 53553.0 |
| 50 | random (mean of 200) | 1.3 | 0.9 | 0.5 | 56067.3 |
| 50 | rsf_survival (v4, challenger) | 8.0 | 5.6 | 2.0 | 53869.0 |
| 100 | lightgbm_no_age (v1, champion) | 13.0 | 9.2 | 7.0 | 51614.0 |
| 100 | random (mean of 200) | 2.9 | 2.0 | 1.2 | 55936.2 |
| 100 | rsf_survival (v4, challenger) | 11.0 | 7.7 | 4.0 | 52946.0 |
| 250 | lightgbm_no_age (v1, champion) | 25.0 | 17.6 | 11.0 | 48951.0 |
| 250 | random (mean of 200) | 7.2 | 5.1 | 2.9 | 55756.9 |
| 250 | rsf_survival (v4, challenger) | 19.0 | 13.4 | 9.0 | 50889.0 |
