# Part 3: which K trucks to service (validation)

Validation: 5,046 vehicles, 136 in classes 1-4 (76 in class 4). Models rank trucks by expected cost avoided. fleet_cost = total cost if the chosen trucks are serviced and the rest are left alone (floor with no service: 57,400). Costs and K are assumptions.

| K | method | caught_1to4 | share_of_1to4_caught_% | caught_c4 | fleet_cost |
|---|---|---|---|---|---|
| 50 | random (mean of 200) | 1.4 | 1.0 | 0.8 | 57286 |
| 50 | highest time_step | 1.0 | 0.7 | 0.0 | 57497 |
| 50 | logistic regression | 3.0 | 2.2 | 3.0 | 56366 |
| 50 | LightGBM (with age) | 7.0 | 5.1 | 6.0 | 54639 |
| 50 | LightGBM (no age) | 8.0 | 5.9 | 6.0 | 54236 |
| 50 | random survival forest (no age) | 7.0 | 5.1 | 7.0 | 54330 |
| 50 | perfect knowledge (upper bound) | 50.0 | 36.8 | 50.0 | 32400 |
| 100 | random (mean of 200) | 2.6 | 1.9 | 1.4 | 57289 |
| 100 | highest time_step | 1.0 | 0.7 | 0.0 | 57997 |
| 100 | logistic regression | 3.0 | 2.2 | 3.0 | 56866 |
| 100 | LightGBM (with age) | 10.0 | 7.4 | 9.0 | 53609 |
| 100 | LightGBM (no age) | 13.0 | 9.6 | 11.0 | 52185 |
| 100 | random survival forest (no age) | 15.0 | 11.0 | 10.0 | 51487 |
| 100 | perfect knowledge (upper bound) | 100.0 | 73.5 | 76.0 | 9800 |
| 250 | random (mean of 200) | 6.9 | 5.0 | 3.8 | 56981 |
| 250 | highest time_step | 2.0 | 1.5 | 0.0 | 59094 |
| 250 | logistic regression | 9.0 | 6.6 | 7.0 | 55721 |
| 250 | LightGBM (with age) | 18.0 | 13.2 | 11.0 | 51772 |
| 250 | LightGBM (no age) | 29.0 | 21.3 | 21.0 | 46664 |
| 250 | random survival forest (no age) | 30.0 | 22.1 | 18.0 | 46692 |
| 250 | perfect knowledge (upper bound) | 136.0 | 100.0 | 76.0 | 798 |

## Unequal job hours (simulated: 4, 8 or 12 hours at random), 800 workshop hours, random survival forest

| plan | trucks | hours | expected_cost_avoided | caught_1to4 | caught_c4 | fleet_cost |
|---|---|---|---|---|---|---|
| knapsack (CP-SAT) | 174 | 800.0 | 4642.0 | 17 | 11 | 51920.0 |
| rank by cost avoided until hours run out | 105 | 800.0 | 3668.4 | 16 | 11 | 51027.0 |
