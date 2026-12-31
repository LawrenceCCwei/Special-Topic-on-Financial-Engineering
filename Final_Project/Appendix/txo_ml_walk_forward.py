"""
Walk-forward ML scaffold for TXO option data.

This file is intentionally a starting point:
- It builds expanding or rolling time-series splits.
- It fits nonlinear models with validation-year hyperparameter selection.
- It refits on train+validation and writes true out-of-sample test results.
- Option-specific feature and target logic can be filled in later.

Example:
    python txo_ml_walk_forward.py --target-col your_target_column
"""

from __future__ import annotations

import argparse
import ast
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier, XGBRegressor, XGBRFClassifier, XGBRFRegressor
except Exception:  # pragma: no cover - handled at runtime.
    XGBClassifier = None
    XGBRegressor = None
    XGBRFClassifier = None
    XGBRFRegressor = None

try:
    import torch
except Exception:  # pragma: no cover - handled at runtime.
    torch = None


LIST_COLUMNS = ["K", "c_last", "c_volume", "p_last", "p_volume", "call_iv", "put_iv"]


@dataclass(frozen=True)
class SplitSpec:
    split_id: int
    train_start_year: int
    train_end_year: int
    val_start_year: int
    val_end_year: int
    test_year: int


@dataclass
class RunConfig:
    input_path: Path
    output_dir: Path
    target_col: str
    task: str
    window_type: str
    train_start_year: int
    initial_train_end_year: int
    val_years: int
    test_start_year: int
    test_end_year: Optional[int]
    rolling_train_years: int
    feature_cols: Optional[List[str]]
    random_state: int
    model_mode: str
    ensemble_top_k: int
    ensemble_weighting: str
    device: str


def parse_option_list(value) -> List[float]:
    if isinstance(value, list):
        return value
    if pd.isna(value):
        return []
    try:
        parsed = ast.literal_eval(str(value).replace("nan", "None"))
    except Exception:
        return []
    if not isinstance(parsed, list):
        return []
    return [np.nan if x is None else float(x) for x in parsed]


def add_list_summary_features(df: pd.DataFrame, list_cols: Iterable[str]) -> pd.DataFrame:
    """Create row-local summary features from option-chain list columns."""
    out = df.copy()
    for col in list_cols:
        if col not in out.columns:
            continue
        parsed = out[col].map(parse_option_list)
        out[f"{col}_count"] = parsed.map(lambda x: int(np.sum(~np.isnan(x))) if len(x) else 0)
        out[f"{col}_mean"] = parsed.map(lambda x: float(np.nanmean(x)) if np.sum(~np.isnan(x)) else np.nan)
        out[f"{col}_std"] = parsed.map(lambda x: float(np.nanstd(x)) if np.sum(~np.isnan(x)) else np.nan)
        out[f"{col}_min"] = parsed.map(lambda x: float(np.nanmin(x)) if np.sum(~np.isnan(x)) else np.nan)
        out[f"{col}_max"] = parsed.map(lambda x: float(np.nanmax(x)) if np.sum(~np.isnan(x)) else np.nan)
    return out


def safe_divide(numerator: float, denominator: float) -> float:
    if denominator is None or np.isnan(denominator) or abs(denominator) < 1e-12:
        return np.nan
    return numerator / denominator


def clean_array(value, iv_like: bool = False) -> np.ndarray:
    arr = np.asarray(parse_option_list(value), dtype=float)
    if arr.size == 0:
        return arr
    if iv_like:
        finite = arr[np.isfinite(arr)]
        if finite.size and np.nanmedian(finite) > 2.0:
            arr = arr / 100.0
    return arr


def nearest_value(x: np.ndarray, y: np.ndarray, target: float, max_gap: float = 0.04) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if not mask.any():
        return np.nan
    x_valid = x[mask]
    y_valid = y[mask]
    idx = int(np.argmin(np.abs(x_valid - target)))
    if abs(x_valid[idx] - target) > max_gap:
        return np.nan
    return float(y_valid[idx])


def sum_finite(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.nan
    return float(np.sum(finite))


def option_chain_predictors(row: pd.Series) -> Dict[str, float]:
    """
    Build option-trading predictors from one Date/expiration chain.

    These are feature candidates only. They do not define the target and they do
    not use future returns.
    """
    s0 = float(row["S0"]) if "S0" in row and pd.notna(row["S0"]) else np.nan
    strikes = clean_array(row.get("K"))
    call_price = clean_array(row.get("c_last"))
    put_price = clean_array(row.get("p_last"))
    call_volume = clean_array(row.get("c_volume"))
    put_volume = clean_array(row.get("p_volume"))
    call_iv = clean_array(row.get("call_iv"), iv_like=True)
    put_iv = clean_array(row.get("put_iv"), iv_like=True)

    lengths = {len(x) for x in [strikes, call_price, put_price, call_volume, put_volume, call_iv, put_iv]}
    if len(lengths) != 1 or len(strikes) == 0 or not np.isfinite(s0) or s0 <= 0:
        return {}

    mny = strikes / s0 - 1.0
    abs_mny = np.abs(mny)
    atm_idx = int(np.nanargmin(abs_mny)) if np.isfinite(abs_mny).any() else 0
    atm_call_iv = nearest_value(mny, call_iv, 0.0)
    atm_put_iv = nearest_value(mny, put_iv, 0.0)
    atm_iv_candidates = [x for x in [atm_call_iv, atm_put_iv] if np.isfinite(x)]
    atm_iv = float(np.mean(atm_iv_candidates)) if atm_iv_candidates else np.nan

    put_3_iv = nearest_value(mny, put_iv, -0.03)
    put_5_iv = nearest_value(mny, put_iv, -0.05)
    put_10_iv = nearest_value(mny, put_iv, -0.10)
    put_15_iv = nearest_value(mny, put_iv, -0.15)
    call_3_iv = nearest_value(mny, call_iv, 0.03)
    call_5_iv = nearest_value(mny, call_iv, 0.05)
    call_10_iv = nearest_value(mny, call_iv, 0.10)

    put_5_price = nearest_value(mny, put_price, -0.05)
    put_10_price = nearest_value(mny, put_price, -0.10)
    put_15_price = nearest_value(mny, put_price, -0.15)
    call_5_price = nearest_value(mny, call_price, 0.05)

    put_vol_sum = sum_finite(put_volume)
    call_vol_sum = sum_finite(call_volume)
    put_notional_volume = sum_finite(put_volume * strikes)
    call_notional_volume = sum_finite(call_volume * strikes)

    atm_call_price = nearest_value(mny, call_price, 0.0)
    atm_put_price = nearest_value(mny, put_price, 0.0)
    atm_straddle = atm_call_price + atm_put_price if np.isfinite(atm_call_price) and np.isfinite(atm_put_price) else np.nan

    return {
        "chain_strike_count": float(len(strikes)),
        "atm_moneyness_abs": float(abs_mny[atm_idx]) if np.isfinite(abs_mny[atm_idx]) else np.nan,
        "atm_iv": atm_iv,
        "atm_call_iv": atm_call_iv,
        "atm_put_iv": atm_put_iv,
        "atm_put_minus_call_iv": atm_put_iv - atm_call_iv,
        "atm_straddle_pct_s0": safe_divide(atm_straddle, s0),
        "put_3_iv": put_3_iv,
        "put_5_iv": put_5_iv,
        "put_10_iv": put_10_iv,
        "put_15_iv": put_15_iv,
        "call_3_iv": call_3_iv,
        "call_5_iv": call_5_iv,
        "call_10_iv": call_10_iv,
        "put_3_skew_vs_atm": put_3_iv - atm_iv,
        "put_5_skew_vs_atm": put_5_iv - atm_iv,
        "put_10_skew_vs_atm": put_10_iv - atm_iv,
        "put_15_skew_vs_atm": put_15_iv - atm_iv,
        "call_5_skew_vs_atm": call_5_iv - atm_iv,
        "risk_reversal_5": call_5_iv - put_5_iv,
        "risk_reversal_10": call_10_iv - put_10_iv,
        "put_skew_5_to_10": put_10_iv - put_5_iv,
        "put_skew_5_to_15": put_15_iv - put_5_iv,
        "smile_butterfly_5": 0.5 * (call_5_iv + put_5_iv) - atm_iv,
        "put_5_price_pct_s0": safe_divide(put_5_price, s0),
        "put_10_price_pct_s0": safe_divide(put_10_price, s0),
        "put_15_price_pct_s0": safe_divide(put_15_price, s0),
        "call_5_price_pct_s0": safe_divide(call_5_price, s0),
        "put_5_10_credit_pct_s0": safe_divide(put_5_price - put_10_price, s0),
        "put_5_15_credit_pct_s0": safe_divide(put_5_price - put_15_price, s0),
        "put_volume_sum": put_vol_sum,
        "call_volume_sum": call_vol_sum,
        "put_call_volume_ratio": safe_divide(put_vol_sum, call_vol_sum),
        "put_call_notional_volume_ratio": safe_divide(put_notional_volume, call_notional_volume),
    }


def add_option_trading_predictors(df: pd.DataFrame) -> pd.DataFrame:
    predictor_rows = df.apply(option_chain_predictors, axis=1, result_type="expand")
    out = pd.concat([df.reset_index(drop=True), predictor_rows.reset_index(drop=True)], axis=1)

    # Same-date term-structure predictors. These use only option chains observable
    # on the current trade date.
    short_atm = out["atm_iv"].where(out["DTE"].between(1, 30)).groupby(out["Date"]).transform("mean")
    mid_atm = out["atm_iv"].where(out["DTE"].between(31, 90)).groupby(out["Date"]).transform("mean")
    long_atm = out["atm_iv"].where(out["DTE"] > 90).groupby(out["Date"]).transform("mean")
    date_atm_mean = out.groupby("Date")["atm_iv"].transform("mean")

    out["date_short_atm_iv"] = short_atm
    out["date_mid_atm_iv"] = mid_atm
    out["date_long_atm_iv"] = long_atm
    out["term_short_minus_mid_atm_iv"] = short_atm - mid_atm
    out["term_mid_minus_long_atm_iv"] = mid_atm - long_atm
    out["atm_iv_vs_same_date_mean"] = out["atm_iv"] - date_atm_mean

    # Lagged underlying predictors. Shift at date level to avoid using future S0.
    daily_s0 = out.groupby("Date")["S0"].first().sort_index()
    daily_features = pd.DataFrame(index=daily_s0.index)
    daily_features["s0_return_1d_lag"] = daily_s0.pct_change().shift(1)
    daily_features["s0_return_5d_lag"] = daily_s0.pct_change(5).shift(1)
    daily_features["s0_realized_vol_20d_lag"] = daily_s0.pct_change().rolling(20).std().shift(1)
    out = out.merge(daily_features, left_on="Date", right_index=True, how="left")
    return out


def build_base_features(raw_df: pd.DataFrame, target_col: str) -> Tuple[pd.DataFrame, List[str]]:
    """
    Build preliminary row-level features.

    Replace or extend this function once the option-specific ML target is clear:
    spread construction, skew z-scores, moneyness buckets, realized PnL labels, etc.
    """
    df = raw_df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    if "expiration_date" in df.columns:
        df["expiration_date"] = pd.to_datetime(df["expiration_date"])
        df["calendar_days_to_expiry"] = (df["expiration_date"] - df["Date"]).dt.days

    df["year"] = df["Date"].dt.year
    df["month"] = df["Date"].dt.month
    df["day_of_week"] = df["Date"].dt.dayofweek

    df = add_list_summary_features(df, LIST_COLUMNS)
    df = add_option_trading_predictors(df)

    exclude = {
        "Date",
        "expiration_date",
        target_col,
    }.union(set(LIST_COLUMNS))

    feature_cols = [
        col
        for col in df.columns
        if col not in exclude and pd.api.types.is_numeric_dtype(df[col])
    ]
    return df, feature_cols


def make_walk_forward_splits(df: pd.DataFrame, cfg: RunConfig) -> List[SplitSpec]:
    years = sorted(df["Date"].dt.year.unique())
    max_year = max(years) if cfg.test_end_year is None else cfg.test_end_year
    specs: List[SplitSpec] = []

    for test_year in range(cfg.test_start_year, max_year + 1):
        val_end = test_year - 1
        val_start = val_end - cfg.val_years + 1
        train_end = val_start - 1

        if cfg.window_type == "expanding":
            train_start = cfg.train_start_year
        elif cfg.window_type == "rolling":
            train_start = train_end - cfg.rolling_train_years + 1
        else:
            raise ValueError(f"Unknown window_type: {cfg.window_type}")

        if train_end < cfg.initial_train_end_year:
            continue
        if train_start > train_end:
            continue

        specs.append(
            SplitSpec(
                split_id=test_year,
                train_start_year=train_start,
                train_end_year=train_end,
                val_start_year=val_start,
                val_end_year=val_end,
                test_year=test_year,
            )
        )
    return specs


def mask_year_range(df: pd.DataFrame, start_year: int, end_year: int) -> pd.Series:
    year = df["Date"].dt.year
    return (year >= start_year) & (year <= end_year)


def param_grid(task: str) -> List[Dict[str, float]]:
    if task == "regression":
        return [
            {"learning_rate": 0.03, "max_leaf_nodes": 15, "l2_regularization": 0.0},
            {"learning_rate": 0.05, "max_leaf_nodes": 31, "l2_regularization": 0.0},
            {"learning_rate": 0.05, "max_leaf_nodes": 31, "l2_regularization": 0.1},
            {"learning_rate": 0.08, "max_leaf_nodes": 63, "l2_regularization": 0.1},
        ]
    return [
        {"learning_rate": 0.03, "max_leaf_nodes": 15, "l2_regularization": 0.0},
        {"learning_rate": 0.05, "max_leaf_nodes": 31, "l2_regularization": 0.0},
        {"learning_rate": 0.05, "max_leaf_nodes": 31, "l2_regularization": 0.1},
        {"learning_rate": 0.08, "max_leaf_nodes": 63, "l2_regularization": 0.1},
    ]


def build_model(task: str, params: Dict[str, float], random_state: int) -> Pipeline:
    model_kwargs = dict(
        max_iter=300,
        learning_rate=params["learning_rate"],
        max_leaf_nodes=int(params["max_leaf_nodes"]),
        l2_regularization=params["l2_regularization"],
        random_state=random_state,
    )
    if task == "regression":
        model = HistGradientBoostingRegressor(**model_kwargs)
    else:
        model = HistGradientBoostingClassifier(**model_kwargs)

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )


def resolve_device(device: str) -> str:
    if device == "auto":
        if torch is not None and torch.cuda.is_available():
            return "cuda"
        return "cpu"
    return device


class TorchFFNRegressor(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        hidden_layer_sizes=(64, 32),
        dropout=0.1,
        learning_rate=0.001,
        weight_decay=0.001,
        max_epochs=64,
        batch_size=4096,
        device="auto",
        random_state=42,
    ):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.device = device
        self.random_state = random_state

    def _build_net(self, n_features: int, out_features: int = 1):
        layers = []
        last = n_features
        for width in self.hidden_layer_sizes:
            layers.append(torch.nn.Linear(last, int(width)))
            layers.append(torch.nn.ReLU())
            layers.append(torch.nn.Dropout(float(self.dropout)))
            last = int(width)
        layers.append(torch.nn.Linear(last, out_features))
        return torch.nn.Sequential(*layers)

    def fit(self, X, y):
        if torch is None:
            raise ImportError("PyTorch is required for GPU FFN.")
        torch.manual_seed(self.random_state)
        self.device_ = resolve_device(self.device)
        X_np = np.asarray(X, dtype=np.float32)
        y_np = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        self.model_ = self._build_net(X_np.shape[1]).to(self.device_)
        optimizer = torch.optim.AdamW(
            self.model_.parameters(),
            lr=float(self.learning_rate),
            weight_decay=float(self.weight_decay),
            amsgrad=True,
        )
        loss_fn = torch.nn.MSELoss()
        dataset = torch.utils.data.TensorDataset(torch.from_numpy(X_np), torch.from_numpy(y_np))
        loader = torch.utils.data.DataLoader(dataset, batch_size=int(self.batch_size), shuffle=True)
        self.model_.train()
        for _ in range(int(self.max_epochs)):
            for xb, yb in loader:
                xb = xb.to(self.device_)
                yb = yb.to(self.device_)
                optimizer.zero_grad()
                loss = loss_fn(self.model_(xb), yb)
                loss.backward()
                optimizer.step()
        return self

    def predict(self, X):
        X_np = np.asarray(X, dtype=np.float32)
        self.model_.eval()
        with torch.no_grad():
            pred = self.model_(torch.from_numpy(X_np).to(self.device_)).detach().cpu().numpy()
        return pred.reshape(-1)


class TorchFFNClassifier(TorchFFNRegressor, ClassifierMixin):
    def fit(self, X, y):
        if torch is None:
            raise ImportError("PyTorch is required for GPU FFN.")
        torch.manual_seed(self.random_state)
        self.device_ = resolve_device(self.device)
        X_np = np.asarray(X, dtype=np.float32)
        y_np = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        self.classes_ = np.array([0, 1])
        self.model_ = self._build_net(X_np.shape[1]).to(self.device_)
        optimizer = torch.optim.AdamW(
            self.model_.parameters(),
            lr=float(self.learning_rate),
            weight_decay=float(self.weight_decay),
            amsgrad=True,
        )
        loss_fn = torch.nn.BCEWithLogitsLoss()
        dataset = torch.utils.data.TensorDataset(torch.from_numpy(X_np), torch.from_numpy(y_np))
        loader = torch.utils.data.DataLoader(dataset, batch_size=int(self.batch_size), shuffle=True)
        self.model_.train()
        for _ in range(int(self.max_epochs)):
            for xb, yb in loader:
                xb = xb.to(self.device_)
                yb = yb.to(self.device_)
                optimizer.zero_grad()
                loss = loss_fn(self.model_(xb), yb)
                loss.backward()
                optimizer.step()
        return self

    def predict_proba(self, X):
        X_np = np.asarray(X, dtype=np.float32)
        self.model_.eval()
        with torch.no_grad():
            logits = self.model_(torch.from_numpy(X_np).to(self.device_))
            prob1 = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
        return np.column_stack([1.0 - prob1, prob1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def ensemble_param_grid(model_class: str, task: str) -> List[Dict[str, float]]:
    """Compact but diverse grids. Top-k validation averaging forms each class ensemble."""
    if model_class == "RF":
        return [
            {"n_estimators": 250, "max_depth": depth, "min_samples_leaf": leaf, "max_features": max_features}
            for depth in [4, 6, 10, None]
            for leaf in [5, 20]
            for max_features in ["sqrt"]
        ]
    if model_class == "GBR":
        return [
            {"n_estimators": n, "learning_rate": lr, "max_depth": depth, "subsample": subsample}
            for n in [100, 200]
            for lr in [0.03, 0.05]
            for depth in [2, 3]
            for subsample in [0.7]
        ]
    if model_class == "Dart":
        return [
            {
                "n_estimators": n,
                "learning_rate": lr,
                "max_depth": depth,
                "subsample": subsample,
                "rate_drop": rate_drop,
            }
            for n in [150, 250]
            for lr in [0.03, 0.05]
            for depth in [2, 3]
            for subsample in [0.8]
            for rate_drop in [0.05]
        ]
    if model_class == "FFN":
        return [
            {
                "hidden_layer_sizes": layers,
                "alpha": alpha,
                "learning_rate_init": lr,
                "dropout": dropout,
                "max_epochs": 16,
                "batch_size": 4096,
            }
            for layers in [(32,), (64,), (64, 32), (128, 64)]
            for alpha in [1e-4, 1e-3]
            for lr in [1e-3]
            for dropout in [0.0, 0.1]
        ]
    raise ValueError(f"Unknown model_class: {model_class}")


def build_class_model(
    model_class: str,
    task: str,
    params: Dict[str, float],
    random_state: int,
    device: str = "auto",
) -> Pipeline:
    resolved_device = resolve_device(device)
    if model_class == "RF":
        if XGBRFRegressor is None or XGBRFClassifier is None:
            raise ImportError("RF ensemble requires xgboost for GPU mode.")
        model_cls = XGBRFRegressor if task == "regression" else XGBRFClassifier
        model = model_cls(
            n_estimators=int(params["n_estimators"]),
            max_depth=params["max_depth"],
            min_child_weight=int(params["min_samples_leaf"]),
            colsample_bynode=0.8 if params["max_features"] == "sqrt" else 1.0,
            subsample=0.8,
            tree_method="hist",
            device=resolved_device,
            objective="reg:squarederror" if task == "regression" else "binary:logistic",
            eval_metric="logloss" if task == "classification" else None,
            n_jobs=1,
            random_state=random_state,
        )
    elif model_class == "GBR":
        if XGBRegressor is None or XGBClassifier is None:
            raise ImportError("GBR ensemble requires xgboost for GPU mode.")
        model_cls = XGBRegressor if task == "regression" else XGBClassifier
        model = model_cls(
            n_estimators=int(params["n_estimators"]),
            learning_rate=params["learning_rate"],
            max_depth=int(params["max_depth"]),
            subsample=params["subsample"],
            colsample_bytree=0.8,
            tree_method="hist",
            device=resolved_device,
            objective="reg:squarederror" if task == "regression" else "binary:logistic",
            eval_metric="logloss" if task == "classification" else None,
            n_jobs=1,
            random_state=random_state,
        )
    elif model_class == "Dart":
        if XGBRegressor is None or XGBClassifier is None:
            raise ImportError("Dart model requires xgboost. Install xgboost or use --model-mode single.")
        if task == "regression":
            model = XGBRegressor(
                booster="dart",
                objective="reg:squarederror",
                n_estimators=int(params["n_estimators"]),
                learning_rate=params["learning_rate"],
                max_depth=int(params["max_depth"]),
                subsample=params["subsample"],
                rate_drop=params["rate_drop"],
                tree_method="hist",
                device=resolved_device,
                n_jobs=1,
                random_state=random_state,
            )
        else:
            model = XGBClassifier(
                booster="dart",
                objective="binary:logistic",
                eval_metric="logloss",
                n_estimators=int(params["n_estimators"]),
                learning_rate=params["learning_rate"],
                max_depth=int(params["max_depth"]),
                subsample=params["subsample"],
                rate_drop=params["rate_drop"],
                tree_method="hist",
                device=resolved_device,
                n_jobs=1,
                random_state=random_state,
            )
    elif model_class == "FFN":
        model_cls = TorchFFNRegressor if task == "regression" else TorchFFNClassifier
        model = model_cls(
            hidden_layer_sizes=tuple(params["hidden_layer_sizes"]),
            dropout=params["dropout"],
            learning_rate=params["learning_rate_init"],
            weight_decay=params["alpha"],
            max_epochs=int(params["max_epochs"]),
            batch_size=int(params["batch_size"]),
            device=resolved_device,
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unknown model_class: {model_class}")

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "rmse": float(mean_squared_error(y_true, y_pred, squared=False)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def classification_metrics(y_true: np.ndarray, pred_label: np.ndarray, pred_score: np.ndarray) -> Dict[str, float]:
    metrics = {"accuracy": float(accuracy_score(y_true, pred_label))}
    if len(np.unique(y_true)) == 2:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, pred_score))
        except ValueError:
            metrics["roc_auc"] = np.nan
    return metrics


def evaluate_model(model: Pipeline, task: str, x: pd.DataFrame, y: pd.Series) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    if task == "regression":
        pred = model.predict(x)
        return regression_metrics(y.to_numpy(), pred), pred, pred

    pred_label = model.predict(x)
    if hasattr(model.named_steps["model"], "predict_proba"):
        pred_score = model.predict_proba(x)[:, 1]
    else:
        pred_score = pred_label
    return classification_metrics(y.to_numpy(), pred_label, pred_score), pred_label, pred_score


def validation_sort_key(task: str, metrics: Dict[str, float]) -> float:
    if task == "regression":
        return metrics["rmse"]
    return -metrics.get("roc_auc", metrics["accuracy"])


def predict_for_ensemble(model: Pipeline, task: str, x: pd.DataFrame) -> np.ndarray:
    if task == "regression":
        return np.asarray(model.predict(x), dtype=float)
    if hasattr(model.named_steps["model"], "predict_proba"):
        return np.asarray(model.predict_proba(x)[:, 1], dtype=float)
    return np.asarray(model.predict(x), dtype=float)


def metrics_from_score(task: str, y_true: pd.Series, score: np.ndarray) -> Dict[str, float]:
    if task == "regression":
        return regression_metrics(y_true.to_numpy(), score)
    label = (score >= 0.5).astype(int)
    return classification_metrics(y_true.to_numpy(), label, score)


def optimize_ensemble_weights(task: str, y_val: pd.Series, class_val_predictions: Dict[str, np.ndarray]) -> Dict[str, float]:
    classes = list(class_val_predictions)
    pred_matrix = np.column_stack([class_val_predictions[name] for name in classes])
    n_classes = len(classes)

    def objective(weights: np.ndarray) -> float:
        pred = pred_matrix @ weights
        if task == "regression":
            return float(mean_squared_error(y_val, pred))
        pred = np.clip(pred, 1e-6, 1 - 1e-6)
        return float(log_loss(y_val, pred))

    result = minimize(
        objective,
        x0=np.full(n_classes, 1.0 / n_classes),
        bounds=[(0.0, 1.0)] * n_classes,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        method="SLSQP",
    )
    if not result.success:
        return {name: 1.0 / n_classes for name in classes}
    return {name: float(weight) for name, weight in zip(classes, result.x)}


def run_nonlinear_ensemble(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    cfg: RunConfig,
    split_id: int,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, Dict[str, float], Dict[str, List[Dict[str, float]]]]:
    model_classes = ["RF", "GBR", "Dart", "FFN"]
    validation_rows = []
    selected_params: Dict[str, List[Dict[str, float]]] = {}
    class_val_predictions: Dict[str, np.ndarray] = {}
    class_test_predictions: Dict[str, np.ndarray] = {}

    for model_class in model_classes:
        candidates = []
        for params in ensemble_param_grid(model_class, cfg.task):
            model = build_class_model(model_class, cfg.task, params, cfg.random_state, cfg.device)
            model.fit(x_train, y_train)
            val_score = predict_for_ensemble(model, cfg.task, x_val)
            val_metrics = metrics_from_score(cfg.task, y_val, val_score)
            candidates.append((validation_sort_key(cfg.task, val_metrics), params, val_metrics, val_score))
            validation_rows.append(
                {
                    "split_id": split_id,
                    "model_class": model_class,
                    "params_json": json.dumps(params, sort_keys=True),
                    **val_metrics,
                }
            )

        candidates.sort(key=lambda x: x[0])
        top = candidates[: max(1, min(cfg.ensemble_top_k, len(candidates)))]
        selected_params[model_class] = [params for _, params, _, _ in top]
        class_val_predictions[model_class] = np.mean(np.column_stack([val_score for _, _, _, val_score in top]), axis=1)

        refit_preds = []
        x_train_val = pd.concat([x_train, x_val], axis=0)
        y_train_val = pd.concat([y_train, y_val], axis=0)
        for params in selected_params[model_class]:
            model = build_class_model(model_class, cfg.task, params, cfg.random_state, cfg.device)
            model.fit(x_train_val, y_train_val)
            refit_preds.append(predict_for_ensemble(model, cfg.task, x_test))
        class_test_predictions[model_class] = np.mean(np.column_stack(refit_preds), axis=1)

    if cfg.ensemble_weighting == "validation_opt":
        weights = optimize_ensemble_weights(cfg.task, y_val, class_val_predictions)
    else:
        weights = {model_class: 1.0 / len(model_classes) for model_class in model_classes}

    test_score = np.zeros(len(y_test), dtype=float)
    for model_class, pred in class_test_predictions.items():
        test_score += weights[model_class] * pred

    if cfg.task == "classification":
        test_label = (test_score >= 0.5).astype(int)
    else:
        test_label = test_score

    return pd.DataFrame(validation_rows), test_label, test_score, weights, selected_params


def run_split(
    df: pd.DataFrame,
    feature_cols: List[str],
    cfg: RunConfig,
    spec: SplitSpec,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_mask = mask_year_range(df, spec.train_start_year, spec.train_end_year)
    val_mask = mask_year_range(df, spec.val_start_year, spec.val_end_year)
    test_mask = df["Date"].dt.year == spec.test_year

    split_df = df.loc[train_mask | val_mask | test_mask].copy()
    split_df = split_df.dropna(subset=[cfg.target_col])

    train = split_df.loc[train_mask]
    val = split_df.loc[val_mask]
    test = split_df.loc[test_mask]

    if train.empty or val.empty or test.empty:
        raise ValueError(f"Split {spec.split_id} has an empty train/val/test segment.")

    x_train, y_train = train[feature_cols], train[cfg.target_col]
    x_val, y_val = val[feature_cols], val[cfg.target_col]
    x_test, y_test = test[feature_cols], test[cfg.target_col]

    if cfg.model_mode == "nen":
        validation_df, pred_label, pred_score, weights, selected_params = run_nonlinear_ensemble(
            x_train, y_train, x_val, y_val, x_test, y_test, cfg, spec.split_id
        )
        test_metrics = metrics_from_score(cfg.task, y_test, pred_score)
        model_info = {
            "model_mode": "nen",
            "ensemble_weighting": cfg.ensemble_weighting,
            "ensemble_weights_json": json.dumps(weights, sort_keys=True),
            "selected_params_json": json.dumps(selected_params, sort_keys=True),
        }
    else:
        val_rows = []
        best = None
        best_score = None

        for params in param_grid(cfg.task):
            model = build_model(cfg.task, params, cfg.random_state)
            model.fit(x_train, y_train)
            metrics, _, _ = evaluate_model(model, cfg.task, x_val, y_val)
            score = validation_sort_key(cfg.task, metrics)
            row = {
                "split_id": spec.split_id,
                "model_class": "single_hist_gbdt",
                "params_json": json.dumps(params, sort_keys=True),
                **metrics,
            }
            val_rows.append(row)

            if best_score is None or score < best_score:
                best_score = score
                best = params

        assert best is not None

        final_model = build_model(cfg.task, best, cfg.random_state)
        train_val = pd.concat([train, val], axis=0)
        final_model.fit(train_val[feature_cols], train_val[cfg.target_col])
        test_metrics, pred_label, pred_score = evaluate_model(final_model, cfg.task, x_test, y_test)
        validation_df = pd.DataFrame(val_rows)
        model_info = {
            "model_mode": "single",
            "ensemble_weighting": "none",
            "ensemble_weights_json": "{}",
            "selected_params_json": json.dumps(best, sort_keys=True),
        }

    pred_df = test[["Date"]].copy()
    if "expiration_date" in test.columns:
        pred_df["expiration_date"] = test["expiration_date"].values
    pred_df["split_id"] = spec.split_id
    pred_df["test_year"] = spec.test_year
    pred_df["y_true"] = y_test.to_numpy()
    pred_df["y_pred"] = pred_label
    pred_df["y_score"] = pred_score
    pred_df["model_mode"] = model_info["model_mode"]
    pred_df["ensemble_weights_json"] = model_info["ensemble_weights_json"]
    pred_df["selected_params_json"] = model_info["selected_params_json"]

    metric_df = pd.DataFrame(
        [
            {
                "split_id": spec.split_id,
                "test_year": spec.test_year,
                "train_start_year": spec.train_start_year,
                "train_end_year": spec.train_end_year,
                "val_start_year": spec.val_start_year,
                "val_end_year": spec.val_end_year,
                "test_rows": len(test),
                **model_info,
                **test_metrics,
            }
        ]
    )
    return validation_df, pred_df, metric_df


def write_split_config(specs: List[SplitSpec], output_dir: Path) -> None:
    rows = [
        {
            "split_id": s.split_id,
            "train_start_year": s.train_start_year,
            "train_end_year": s.train_end_year,
            "val_start_year": s.val_start_year,
            "val_end_year": s.val_end_year,
            "test_year": s.test_year,
        }
        for s in specs
    ]
    pd.DataFrame(rows).to_csv(output_dir / "splits_config.csv", index=False)


def parse_args() -> RunConfig:
    parser = argparse.ArgumentParser(description="TXO nonlinear ML walk-forward scaffold.")
    parser.add_argument("--input", default="txo_options (2).csv", help="Input TXO option CSV.")
    parser.add_argument("--output-dir", default="ml_walk_forward_outputs", help="Output directory.")
    parser.add_argument("--target-col", required=True, help="Target column already present in the input file.")
    parser.add_argument("--task", choices=["regression", "classification"], default="regression")
    parser.add_argument("--window-type", choices=["expanding", "rolling"], default="expanding")
    parser.add_argument("--train-start-year", type=int, default=2002)
    parser.add_argument("--initial-train-end-year", type=int, default=2006)
    parser.add_argument("--val-years", type=int, default=2)
    parser.add_argument("--test-start-year", type=int, default=2009)
    parser.add_argument("--test-end-year", type=int, default=None)
    parser.add_argument("--rolling-train-years", type=int, default=5)
    parser.add_argument(
        "--model-mode",
        choices=["single", "nen"],
        default="nen",
        help="single uses one nonlinear GBDT. nen uses RF/GBR/Dart/FFN nonlinear ensemble.",
    )
    parser.add_argument(
        "--ensemble-top-k",
        type=int,
        default=8,
        help="Number of best validation hyperparameter settings to average inside each model class.",
    )
    parser.add_argument(
        "--ensemble-weighting",
        choices=["equal", "validation_opt"],
        default="equal",
        help="equal averages RF/GBR/Dart/FFN. validation_opt learns nonnegative weights on validation only.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Device for GPU-capable N-En models. auto uses CUDA when available.",
    )
    parser.add_argument(
        "--feature-cols",
        default=None,
        help="Comma-separated feature columns. If omitted, numeric row-local features are auto-selected.",
    )
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    feature_cols = None
    if args.feature_cols:
        feature_cols = [x.strip() for x in args.feature_cols.split(",") if x.strip()]

    return RunConfig(
        input_path=Path(args.input),
        output_dir=Path(args.output_dir),
        target_col=args.target_col,
        task=args.task,
        window_type=args.window_type,
        train_start_year=args.train_start_year,
        initial_train_end_year=args.initial_train_end_year,
        val_years=args.val_years,
        test_start_year=args.test_start_year,
        test_end_year=args.test_end_year,
        rolling_train_years=args.rolling_train_years,
        feature_cols=feature_cols,
        random_state=args.random_state,
        model_mode=args.model_mode,
        ensemble_top_k=args.ensemble_top_k,
        ensemble_weighting=args.ensemble_weighting,
        device=args.device,
    )


def main() -> None:
    cfg = parse_args()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(cfg.input_path)
    raw["Date"] = pd.to_datetime(raw["Date"])

    if cfg.target_col not in raw.columns:
        raise ValueError(
            f"Target column '{cfg.target_col}' is not in {cfg.input_path}. "
            "Add your ML label first, or edit build_base_features/create_target logic."
        )

    df, auto_feature_cols = build_base_features(raw, cfg.target_col)
    feature_cols = cfg.feature_cols or auto_feature_cols

    missing_features = [col for col in feature_cols if col not in df.columns]
    if missing_features:
        raise ValueError(f"Missing feature columns: {missing_features}")

    specs = make_walk_forward_splits(df, cfg)
    if not specs:
        raise ValueError("No valid walk-forward splits were generated. Check year settings.")

    write_split_config(specs, cfg.output_dir)

    validation_frames = []
    prediction_frames = []
    metric_frames = []

    for spec in specs:
        print(
            f"Running split {spec.split_id}: "
            f"train {spec.train_start_year}-{spec.train_end_year}, "
            f"val {spec.val_start_year}-{spec.val_end_year}, "
            f"test {spec.test_year}"
        )
        val_df, pred_df, metric_df = run_split(df, feature_cols, cfg, spec)
        validation_frames.append(val_df)
        prediction_frames.append(pred_df)
        metric_frames.append(metric_df)

    validation_results = pd.concat(validation_frames, ignore_index=True)
    test_predictions = pd.concat(prediction_frames, ignore_index=True)
    test_metrics = pd.concat(metric_frames, ignore_index=True)

    validation_results.to_csv(cfg.output_dir / "validation_results.csv", index=False)
    test_predictions.to_csv(cfg.output_dir / "test_predictions.csv", index=False)
    test_metrics.to_csv(cfg.output_dir / "oos_metrics_by_year.csv", index=False)

    if cfg.task == "regression":
        overall = regression_metrics(test_predictions["y_true"].to_numpy(), test_predictions["y_pred"].to_numpy())
    else:
        overall = classification_metrics(
            test_predictions["y_true"].to_numpy(),
            test_predictions["y_pred"].to_numpy(),
            test_predictions["y_score"].to_numpy(),
        )
    pd.DataFrame([{**overall, "rows": len(test_predictions)}]).to_csv(
        cfg.output_dir / "oos_overall_metrics.csv",
        index=False,
    )

    print(f"Done. Outputs written to: {cfg.output_dir.resolve()}")
    print(f"Feature count: {len(feature_cols)}")
    print(f"Features: {feature_cols}")


if __name__ == "__main__":
    main()
