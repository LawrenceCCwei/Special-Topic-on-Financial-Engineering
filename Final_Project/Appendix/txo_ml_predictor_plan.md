# TXO Option ML Predictor Plan

This is the current concrete design for the nonlinear ML workflow.

## Evaluation Contract

- Use walk-forward out-of-sample testing.
- Default split style is expanding:
  - First split: train 2002-2006, validation 2007-2008, test 2009.
  - Then move the test year forward one year at a time.
- Validation is only for model and parameter selection.
- Test years are never used for fitting preprocessing, feature selection, model parameters, or thresholds.
- Models should stay nonlinear.
- Current default model mode is `nen`, a nonlinear ensemble inspired by the paper setup:
  - RF: Random Forest.
  - GBR: Gradient-Boosted Regression Trees.
  - Dart: XGBoost gradient boosting with dropout.
  - FFN: Fully-connected feed-forward neural network.
- GPU policy for our implementation:
  - RF, GBR, and Dart are implemented with XGBoost GPU mode when CUDA is available.
  - FFN is implemented with PyTorch and moves tensors/model to CUDA when available.
  - Use `--device cuda` to require GPU explicitly.

## Nonlinear Ensemble Design

Implemented in `txo_ml_walk_forward.py`.

For each walk-forward split:

1. Train each candidate hyperparameter setting on the train period only.
2. Rank candidates by validation performance.
3. Keep the best `ensemble_top_k` settings inside each model class.
4. Average predictions inside each model class:
   - `RF = average(best k RF predictions)`
   - `GBR = average(best k GBR predictions)`
   - `Dart = average(best k Dart predictions)`
   - `FFN = average(best k FFN predictions)`
5. Combine model classes:
   - Equal-weight default:
     - `N-En = 0.25 * RF + 0.25 * GBR + 0.25 * Dart + 0.25 * FFN`
   - Optional validation-optimized weights:
     - nonnegative weights.
     - weights sum to 1.
     - fitted on validation only.
     - frozen before test evaluation.

CLI examples:

```powershell
python txo_ml_walk_forward.py --target-col target_return --task regression --model-mode nen
python txo_ml_walk_forward.py --target-col target_return --task regression --model-mode nen --ensemble-weighting validation_opt
python txo_ml_walk_forward.py --target-col target_label --task classification --model-mode nen
python txo_ml_walk_forward.py --target-col target_return --task regression --model-mode nen --device cuda
```

The validation-optimized weight option is the Auto-Quant-style extension point:
it can search for better model-class weights, but it must never optimize on test results.

## Current Predictor Groups

The first feature batch is implemented in `txo_ml_walk_forward.py`.

### Chain Shape

- `chain_strike_count`
- `atm_moneyness_abs`
- list summaries for `K`, `c_last`, `p_last`, `call_iv`, `put_iv`, `c_volume`, `p_volume`

Purpose: capture chain density, available strike coverage, and rough data quality.

### ATM Volatility

- `atm_iv`
- `atm_call_iv`
- `atm_put_iv`
- `atm_put_minus_call_iv`
- `atm_straddle_pct_s0`

Purpose: capture current volatility level and near-ATM option richness.

### Skew / Smile

- `put_3_skew_vs_atm`
- `put_5_skew_vs_atm`
- `put_10_skew_vs_atm`
- `put_15_skew_vs_atm`
- `call_5_skew_vs_atm`
- `risk_reversal_5`
- `risk_reversal_10`
- `put_skew_5_to_10`
- `put_skew_5_to_15`
- `smile_butterfly_5`

Purpose: capture downside demand, wing steepness, risk reversal, and smile curvature.

### Spread Pricing

- `put_5_price_pct_s0`
- `put_10_price_pct_s0`
- `put_15_price_pct_s0`
- `call_5_price_pct_s0`
- `put_5_10_credit_pct_s0`
- `put_5_15_credit_pct_s0`

Purpose: capture tradeable short-put-spread premium proxies normalized by underlying level.

### Flow / Liquidity

- `put_volume_sum`
- `call_volume_sum`
- `put_call_volume_ratio`
- `put_call_notional_volume_ratio`

Purpose: capture put/call pressure and rough liquidity. Early TXO rows may have missing volume, so the model pipeline imputes missing values inside each split.

### Term Structure

- `date_short_atm_iv`
- `date_mid_atm_iv`
- `date_long_atm_iv`
- `term_short_minus_mid_atm_iv`
- `term_mid_minus_long_atm_iv`
- `atm_iv_vs_same_date_mean`

Purpose: capture whether short-dated volatility is elevated versus medium/long expiries.

### Underlying History

- `s0_return_1d_lag`
- `s0_return_5d_lag`
- `s0_realized_vol_20d_lag`

Purpose: capture recent market direction and realized volatility without using future information.

## Next Items To Define

- Target label:
  - classification example: whether a short put spread has positive PnL after N days.
  - regression example: realized spread return or PnL normalized by max loss.
- Trade construction:
  - target DTE buckets.
  - near/far put moneyness.
  - holding horizon or TP/SL rule.
- Cost assumptions:
  - commission.
  - slippage.
  - bid/ask proxy if available.
- Output trading metrics:
  - OOS hit rate.
  - OOS Sharpe.
  - max drawdown.
  - average annual trades.
  - turnover and exposure.
