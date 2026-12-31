# TXO SABR Feature Importance Analysis

SABR beta is fixed at `0.5`. Feature importance is measured by walk-forward out-of-sample permutation importance.

Average OOS AUC: `0.7213`
Average OOS logloss: `0.5275`

## Top Features

| Rank | Feature | Group | Mean AUC Drop | Mean Logloss Increase |
|---:|---|---|---:|---:|
| 1 | `DTE` | Original Option | 0.028160 | 0.022919 |
| 2 | `net_premium` | Original Option | 0.014970 | 0.010841 |
| 3 | `strategy_theta` | Greeks | 0.014605 | 0.010771 |
| 4 | `long_call_sabr_residual` | SABR | 0.007485 | 0.002320 |
| 5 | `put_call_gap_z` | Original Option | 0.005634 | 0.003410 |
| 6 | `strategy_vega` | Greeks | 0.004663 | 0.003254 |
| 7 | `premium_to_width` | Original Option | 0.002916 | 0.002513 |
| 8 | `tau` | Original Option | 0.001925 | 0.001626 |
| 9 | `protective_put_skew` | Original Option | 0.001670 | 0.000782 |
| 10 | `protective_put_sabr_residual` | SABR | 0.001592 | 0.000572 |
| 11 | `drawdown_60d` | Market Regime | 0.001517 | 0.000488 |
| 12 | `drawdown_20d` | Market Regime | 0.001416 | 0.000600 |
| 13 | `strategy_delta` | Greeks | 0.001310 | 0.001525 |
| 14 | `sabr_rmse` | SABR | 0.001287 | -0.000126 |
| 15 | `sabr_put_skew` | SABR | 0.001206 | 0.000648 |
| 16 | `short_put_sabr_residual` | SABR | 0.001017 | 0.001231 |
| 17 | `realized_vol_60d` | Market Regime | 0.000951 | 0.001461 |
| 18 | `long_call_iv` | Original Option | 0.000901 | 0.000556 |
| 19 | `short_put_moneyness` | Original Option | 0.000614 | 0.000191 |
| 20 | `sabr_put_call_residual_gap` | SABR | 0.000531 | -0.000797 |

## Feature Groups

| Group | Sum Mean AUC Drop | Average Mean AUC Drop | Feature Count |
|---|---:|---:|---:|
| Original Option | 0.054899 | 0.002889 | 19 |
| Greeks | 0.020765 | 0.005191 | 4 |
| SABR | 0.009005 | 0.000500 | 18 |
| IV-RV | -0.001751 | -0.001751 | 1 |
| Market Regime | -0.003782 | -0.000344 | 11 |

## Interpretation

A positive AUC drop means the model became worse after that feature was randomly permuted in the test set. Larger values indicate stronger out-of-sample importance.
SABR features are useful if their permutation drops are comparable to, or larger than, the original option-only predictors such as IV-RV spread, skew, moneyness, and strategy Greeks.