"""
Polars-first option-only predictor builder and simplified nonlinear ensemble.

All data preparation, feature engineering, coverage reports, and walk-forward
splits use Polars. The only conversion boundary is model fitting/prediction,
where XGBoost and PyTorch require NumPy arrays or tensors.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import polars as pl
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, log_loss, mean_squared_error, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None

try:
    import torch
except Exception:  # pragma: no cover
    torch = None

try:
    from xgboost import XGBClassifier, XGBRegressor, XGBRFClassifier, XGBRFRegressor
except Exception:  # pragma: no cover
    XGBClassifier = None
    XGBRegressor = None
    XGBRFClassifier = None
    XGBRFRegressor = None

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
except Exception:  # pragma: no cover
    optuna = None


LIST_COLUMNS = ["K", "c_last", "c_volume", "p_last", "p_volume", "call_iv", "put_iv"]
MODEL_ORDER = ["RF", "GBR", "Dart", "FFN"]
FEATURE_COLUMNS = [
    "DTE",
    "tau",
    "moneyness",
    "log_moneyness",
    "standardized_moneyness",
    "call_iv",
    "put_iv",
    "iv_mid",
    "ATM_IV",
    "put_iv_minus_call_iv",
    "IV_skew",
    "c_volume",
    "p_volume",
    "total_volume",
    "put_call_volume_ratio",
    "volume_imbalance",
    "straddle_price",
    "straddle_yield",
    "realized_vol_20d",
    "IV_RV_spread",
    "bs_delta",
    "bs_call_delta",
    "bs_put_delta",
    "bs_gamma",
    "bs_theta",
    "bs_call_theta",
    "bs_put_theta",
    "bs_vega",
]

SEAGULL_RETURN_FEATURES = [
    "DTE",
    "tau",
    "short_put_moneyness",
    "long_call_moneyness",
    "protective_put_moneyness",
    "put_spread_width",
    "net_premium",
    "premium_to_width",
    "max_loss",
    "ATM_IV",
    "short_put_iv",
    "long_call_iv",
    "protective_put_iv",
    "put_skew",
    "put_call_iv_gap",
    "protective_put_skew",
    "smile_curvature",
    "skew_z",
    "put_call_gap_z",
    "IV_RV_spread",
    "realized_vol_5d",
    "realized_vol_20d",
    "realized_vol_60d",
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "drawdown_20d",
    "drawdown_60d",
    "MA_gap_20_60",
    "high_vol_dummy",
    "bear_regime_dummy",
    "strategy_delta",
    "strategy_gamma",
    "strategy_theta",
    "strategy_vega",
]

SEAGULL_VOL_FEATURES = [
    "ATM_IV",
    "put_skew",
    "put_call_iv_gap",
    "smile_curvature",
    "skew_z",
    "put_call_gap_z",
    "IV_RV_spread",
    "realized_vol_5d",
    "realized_vol_20d",
    "realized_vol_60d",
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "drawdown_20d",
    "drawdown_60d",
    "MA_gap_20_60",
    "high_vol_dummy",
    "bear_regime_dummy",
]


@dataclass(frozen=True)
class SplitSpec:
    split_id: int
    train_start_year: int
    train_end_year: int
    val_start_year: int
    val_end_year: int
    test_year: int


@dataclass(frozen=True)
class StrategyThresholds:
    baseline_skew: float = 1.25
    ml_skew: float = 1.0
    ml_good: float = 0.55
    ml_vol: float = 0.70


class TorchFFNRegressor:
    def __init__(
        self,
        hidden_layer_sizes=(64, 32),
        dropout=0.1,
        learning_rate=0.001,
        weight_decay=0.001,
        max_epochs=16,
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

    def _device(self) -> str:
        if self.device == "auto":
            return "cuda" if torch is not None and torch.cuda.is_available() else "cpu"
        return self.device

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
            raise ImportError("PyTorch is required for FFN.")
        torch.manual_seed(self.random_state)
        self.device_ = self._device()
        x_np = np.asarray(X, dtype=np.float32)
        y_np = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        self.model_ = self._build_net(x_np.shape[1]).to(self.device_)
        optimizer = torch.optim.AdamW(
            self.model_.parameters(),
            lr=float(self.learning_rate),
            weight_decay=float(self.weight_decay),
            amsgrad=True,
        )
        loss_fn = torch.nn.MSELoss()
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(torch.from_numpy(x_np), torch.from_numpy(y_np)),
            batch_size=int(self.batch_size),
            shuffle=True,
        )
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
        x_np = np.asarray(X, dtype=np.float32)
        self.model_.eval()
        with torch.no_grad():
            pred = self.model_(torch.from_numpy(x_np).to(self.device_)).detach().cpu().numpy()
        return pred.reshape(-1)


class TorchFFNClassifier(TorchFFNRegressor):
    def fit(self, X, y):
        if torch is None:
            raise ImportError("PyTorch is required for FFN.")
        torch.manual_seed(self.random_state)
        self.device_ = self._device()
        x_np = np.asarray(X, dtype=np.float32)
        y_np = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        self.classes_ = np.array([0, 1])
        self.model_ = self._build_net(x_np.shape[1]).to(self.device_)
        optimizer = torch.optim.AdamW(
            self.model_.parameters(),
            lr=float(self.learning_rate),
            weight_decay=float(self.weight_decay),
            amsgrad=True,
        )
        loss_fn = torch.nn.BCEWithLogitsLoss()
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(torch.from_numpy(x_np), torch.from_numpy(y_np)),
            batch_size=int(self.batch_size),
            shuffle=True,
        )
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
        x_np = np.asarray(X, dtype=np.float32)
        self.model_.eval()
        with torch.no_grad():
            logits = self.model_(torch.from_numpy(x_np).to(self.device_))
            prob1 = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
        return np.column_stack([1.0 - prob1, prob1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def parse_list_expr(col_name: str) -> pl.Expr:
    return (
        pl.col(col_name)
        .str.replace_all("nan", "null")
        .str.json_decode(pl.List(pl.Float64))
        .alias(col_name)
    )


def read_and_expand_option_rows(input_path: Path) -> pl.DataFrame:
    raw = pl.read_csv(input_path, infer_schema_length=1000, try_parse_dates=False)
    print(f"Input columns: {raw.columns}")
    if "expiration" in raw.columns and "expiration_date" not in raw.columns:
        raw = raw.rename({"expiration": "expiration_date"})

    parsed = (
        raw.with_columns(
            pl.col("Date").str.to_date().alias("Date"),
            pl.col("expiration_date").str.to_date().alias("expiration_date"),
        )
        .with_columns([parse_list_expr(col) for col in LIST_COLUMNS])
    )

    checked = parsed.with_columns([pl.col(col).list.len().alias(f"{col}_len") for col in LIST_COLUMNS])
    valid_mask = pl.all_horizontal([pl.col(f"{col}_len") == pl.col("K_len") for col in LIST_COLUMNS])
    valid = checked.filter(valid_mask).drop([f"{col}_len" for col in LIST_COLUMNS])
    skipped = checked.height - valid.height
    if skipped:
        print(f"Skipped rows with mismatched list lengths: {skipped}")

    expanded = valid.explode(LIST_COLUMNS)
    for col in ["S0", "r", "DTE"] + LIST_COLUMNS:
        expanded = expanded.with_columns(pl.col(col).cast(pl.Float64))

    iv_median = (
        pl.concat(
            [
                expanded.select(pl.col("call_iv").alias("iv")),
                expanded.select(pl.col("put_iv").alias("iv")),
            ],
            how="vertical",
        )
        .filter(pl.col("iv").is_not_null())
        .select(pl.col("iv").median())
        .item()
    )
    if iv_median is not None and iv_median > 2.0:
        expanded = expanded.with_columns((pl.col("call_iv") / 100.0).alias("call_iv"), (pl.col("put_iv") / 100.0).alias("put_iv"))
    return expanded


def normal_cdf_expr(x: pl.Expr) -> pl.Expr:
    """Abramowitz-Stegun style approximation as a Polars expression."""
    p = 0.2316419
    b1 = 0.319381530
    b2 = -0.356563782
    b3 = 1.781477937
    b4 = -1.821255978
    b5 = 1.330274429
    ax = x.abs()
    t = 1.0 / (1.0 + p * ax)
    poly = (((((b5 * t + b4) * t + b3) * t + b2) * t + b1) * t)
    pdf = (-0.5 * ax.pow(2)).exp() / np.sqrt(2.0 * np.pi)
    approx_pos = 1.0 - pdf * poly
    return pl.when(x >= 0).then(approx_pos).otherwise(1.0 - approx_pos)


def add_option_only_predictors(df: pl.DataFrame) -> pl.DataFrame:
    base = df.with_columns(
        (pl.col("DTE") / 365.0).alias("tau"),
        (pl.col("K") / pl.col("S0")).alias("moneyness"),
    ).with_columns(
        pl.col("moneyness").log().alias("log_moneyness"),
        pl.mean_horizontal("call_iv", "put_iv").alias("iv_mid"),
    )

    atm_rows = (
        base.filter(pl.col("iv_mid").is_not_null())
        .with_columns(pl.col("log_moneyness").abs().alias("_abs_log_moneyness"))
        .sort(["Date", "expiration_date", "_abs_log_moneyness"])
        .group_by(["Date", "expiration_date"], maintain_order=True)
        .agg(pl.first("iv_mid").alias("ATM_IV"))
    )
    out = base.join(atm_rows, on=["Date", "expiration_date"], how="left")

    nearest_call = (
        out.filter(pl.col("c_last").is_not_null())
        .with_columns(pl.col("log_moneyness").abs().alias("_abs_log_moneyness"))
        .sort(["Date", "expiration_date", "_abs_log_moneyness"])
        .group_by(["Date", "expiration_date"], maintain_order=True)
        .agg(pl.first("c_last").alias("nearest_atm_call_price"), pl.first("call_iv").alias("nearest_atm_call_iv"))
    )
    nearest_put = (
        out.filter(pl.col("p_last").is_not_null())
        .with_columns(pl.col("log_moneyness").abs().alias("_abs_log_moneyness"))
        .sort(["Date", "expiration_date", "_abs_log_moneyness"])
        .group_by(["Date", "expiration_date"], maintain_order=True)
        .agg(pl.first("p_last").alias("nearest_atm_put_price"), pl.first("put_iv").alias("nearest_atm_put_iv"))
    )
    out = out.join(nearest_call, on=["Date", "expiration_date"], how="left").join(nearest_put, on=["Date", "expiration_date"], how="left")

    out = out.with_columns(
        (pl.col("log_moneyness") / (pl.col("ATM_IV") * pl.col("tau").sqrt())).alias("standardized_moneyness"),
        (pl.col("put_iv") - pl.col("call_iv")).alias("_row_put_minus_call"),
        (pl.col("nearest_atm_put_iv") - pl.col("nearest_atm_call_iv")).alias("_atm_put_minus_call"),
        (pl.col("put_iv") - pl.col("ATM_IV")).alias("IV_skew"),
        (pl.col("c_volume") + pl.col("p_volume")).alias("total_volume"),
    ).with_columns(
        pl.coalesce(["_row_put_minus_call", "_atm_put_minus_call"]).alias("put_iv_minus_call_iv"),
        (pl.col("p_volume") / pl.when(pl.col("c_volume") == 0).then(None).otherwise(pl.col("c_volume"))).alias("put_call_volume_ratio"),
        ((pl.col("p_volume") - pl.col("c_volume")) / pl.when(pl.col("total_volume") == 0).then(None).otherwise(pl.col("total_volume"))).alias("volume_imbalance"),
        pl.coalesce([pl.col("c_last") + pl.col("p_last"), pl.col("nearest_atm_call_price") + pl.col("nearest_atm_put_price")]).alias("straddle_price"),
    ).with_columns(
        (pl.col("straddle_price") / pl.col("S0")).alias("straddle_yield")
    )

    daily_rv = (
        out.group_by("Date")
        .agg(pl.first("S0").alias("daily_S0"))
        .sort("Date")
        .with_columns((pl.col("daily_S0").pct_change().rolling_std(window_size=20).shift(1) * np.sqrt(252.0)).alias("realized_vol_20d"))
        .select("Date", "realized_vol_20d")
    )
    out = out.join(daily_rv, on="Date", how="left").with_columns((pl.col("ATM_IV") - pl.col("realized_vol_20d")).alias("IV_RV_spread"))

    sigma = pl.coalesce(["iv_mid", "ATM_IV"])
    sqrt_tau = pl.col("tau").sqrt()
    d1 = ((pl.col("S0") / pl.col("K")).log() + (pl.col("r") + 0.5 * sigma.pow(2)) * pl.col("tau")) / (sigma * sqrt_tau)
    d2 = d1 - sigma * sqrt_tau
    pdf_d1 = (-0.5 * d1.pow(2)).exp() / np.sqrt(2.0 * np.pi)
    call_delta = normal_cdf_expr(d1)
    put_delta = call_delta - 1.0
    call_theta_annual = -pl.col("S0") * pdf_d1 * sigma / (2.0 * sqrt_tau) - pl.col("r") * pl.col("K") * (-pl.col("r") * pl.col("tau")).exp() * normal_cdf_expr(d2)
    put_theta_annual = -pl.col("S0") * pdf_d1 * sigma / (2.0 * sqrt_tau) + pl.col("r") * pl.col("K") * (-pl.col("r") * pl.col("tau")).exp() * normal_cdf_expr(-d2)

    valid = (pl.col("S0") > 0) & (pl.col("K") > 0) & (pl.col("tau") > 0) & (sigma > 0)
    out = out.with_columns(
        pl.when(valid).then(call_delta).otherwise(None).alias("bs_delta"),
        pl.when(valid).then(call_delta).otherwise(None).alias("bs_call_delta"),
        pl.when(valid).then(put_delta).otherwise(None).alias("bs_put_delta"),
        pl.when(valid).then(pdf_d1 / (pl.col("S0") * sigma * sqrt_tau)).otherwise(None).alias("bs_gamma"),
        pl.when(valid).then(call_theta_annual / 365.0).otherwise(None).alias("bs_theta"),
        pl.when(valid).then(call_theta_annual / 365.0).otherwise(None).alias("bs_call_theta"),
        pl.when(valid).then(put_theta_annual / 365.0).otherwise(None).alias("bs_put_theta"),
        pl.when(valid).then(pl.col("S0") * pdf_d1 * sqrt_tau / 100.0).otherwise(None).alias("bs_vega"),
    )
    return out


def model_grid(model_name: str) -> List[Dict]:
    if model_name == "RF":
        return [{"n_estimators": 200, "max_depth": depth, "subsample": 0.8, "colsample_bynode": 0.8} for depth in [3, 5, 8]]
    if model_name == "GBR":
        return [
            {"n_estimators": n, "learning_rate": lr, "max_depth": depth, "subsample": 0.8}
            for n in [100, 200]
            for lr in [0.03, 0.05]
            for depth in [2, 3]
        ]
    if model_name == "Dart":
        return [
            {"n_estimators": 150, "learning_rate": lr, "max_depth": depth, "subsample": 0.8, "rate_drop": 0.05}
            for lr in [0.03, 0.05]
            for depth in [2, 3]
        ]
    if model_name == "FFN":
        return [
            {"hidden_layer_sizes": layers, "dropout": dropout, "learning_rate": 0.001, "weight_decay": 0.001}
            for layers in [(64,), (64, 32)]
            for dropout in [0.0, 0.1]
        ]
    raise ValueError(model_name)


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch is not None and torch.cuda.is_available() else "cpu"
    return device


def build_model(model_name: str, task: str, params: Dict, device: str, random_state: int):
    resolved = resolve_device(device)
    if model_name == "RF":
        model_cls = XGBRFRegressor if task == "regression" else XGBRFClassifier
        model = model_cls(
            objective="reg:squarederror" if task == "regression" else "binary:logistic",
            eval_metric=None if task == "regression" else "logloss",
            tree_method="hist",
            device=resolved,
            random_state=random_state,
            n_jobs=1,
            **params,
        )
    elif model_name in {"GBR", "Dart"}:
        model_cls = XGBRegressor if task == "regression" else XGBClassifier
        model = model_cls(
            booster="dart" if model_name == "Dart" else "gbtree",
            objective="reg:squarederror" if task == "regression" else "binary:logistic",
            eval_metric=None if task == "regression" else "logloss",
            tree_method="hist",
            device=resolved,
            random_state=random_state,
            n_jobs=1,
            **params,
        )
    elif model_name == "FFN":
        model_cls = TorchFFNRegressor if task == "regression" else TorchFFNClassifier
        model = model_cls(device=resolved, random_state=random_state, **params)
    else:
        raise ValueError(model_name)
    return Pipeline(steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("model", model)])


def parse_params_json(params_json: str) -> Dict:
    params = json.loads(params_json or "{}")
    if "hidden_layer_sizes" in params and isinstance(params["hidden_layer_sizes"], list):
        params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
    return params


def load_hyperparameter_overrides(path: Optional[Path]) -> Dict[Tuple[str, int, str], List[Dict]]:
    if path is None:
        return {}
    if not path.exists():
        raise FileNotFoundError(f"Missing hyperparameter best file: {path}")
    best = pl.read_csv(path)
    required = {"model_type", "model_name", "test_year", "best_params_json"}
    missing = required.difference(best.columns)
    if missing:
        raise ValueError(f"Hyperparameter best file is missing columns: {sorted(missing)}")
    overrides: Dict[Tuple[str, int, str], List[Dict]] = {}
    for row in best.select(["model_type", "model_name", "test_year", "best_params_json"]).to_dicts():
        key = (str(row["model_type"]), int(row["test_year"]), str(row["model_name"]))
        overrides[key] = [parse_params_json(str(row["best_params_json"]))]
    print(f"Loaded Optuna hyperparameter overrides: {len(overrides)} model/window parameter sets from {path.resolve()}")
    return overrides


def to_numpy(df: pl.DataFrame, cols: List[str]) -> np.ndarray:
    return df.select(cols).to_numpy()


def target_numpy(df: pl.DataFrame, target_col: str) -> np.ndarray:
    return df.select(target_col).to_numpy().reshape(-1)


def predict_score(model, task: str, x: np.ndarray) -> np.ndarray:
    if task == "classification" and hasattr(model.named_steps["model"], "predict_proba"):
        return model.predict_proba(x)[:, 1]
    return np.asarray(model.predict(x), dtype=float)


def validation_loss(task: str, y: np.ndarray, pred: np.ndarray) -> float:
    if task == "classification":
        label = (pred >= 0.5).astype(int)
        return -roc_auc_score(y, pred) if len(np.unique(y)) == 2 else -accuracy_score(y, label)
    return mean_squared_error(y, pred)


def classification_logloss(y: np.ndarray, pred: np.ndarray) -> float:
    clipped = np.clip(pred, 1e-6, 1 - 1e-6)
    return float(log_loss(y, clipped, labels=[0, 1]))


def weighted_average_predictions(class_preds: Dict[str, np.ndarray], weights: Dict[str, float]) -> np.ndarray:
    columns = [class_preds[name] * weights.get(name, 0.0) for name in MODEL_ORDER]
    return np.sum(np.column_stack(columns), axis=1)


def normalize_weight_values(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=float)
    arr = np.where(np.isfinite(arr), np.maximum(arr, 0.0), 0.0)
    if float(arr.sum()) <= 0.0:
        arr = np.ones(len(MODEL_ORDER), dtype=float)
    arr = arr / arr.sum()
    return {name: float(weight) for name, weight in zip(MODEL_ORDER, arr)}


def optimize_ensemble_weights(
    y_val: np.ndarray,
    class_val_preds: Dict[str, np.ndarray],
    n_trials: int = 100,
    seed: int = 42,
) -> Tuple[Dict[str, float], float, bool]:
    n_trials = max(int(n_trials), 1)

    def score_from_values(values: List[float]) -> Tuple[Dict[str, float], float]:
        weights = normalize_weight_values(values)
        pred = weighted_average_predictions(class_val_preds, weights)
        return weights, classification_logloss(y_val, pred)

    if optuna is not None:
        sampler = optuna.samplers.TPESampler(seed=seed)
        study = optuna.create_study(direction="minimize", sampler=sampler)

        def objective(trial) -> float:
            values = [trial.suggest_float(f"w_{name.lower()}", 0.0, 1.0) for name in MODEL_ORDER]
            _, score = score_from_values(values)
            return score

        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        best_values = [study.best_trial.params.get(f"w_{name.lower()}", 0.0) for name in MODEL_ORDER]
        weights, score = score_from_values(best_values)
        return weights, score, True

    rng = np.random.default_rng(seed)
    best_weights, best_score = score_from_values([1.0, 1.0, 1.0, 1.0])
    for _ in range(n_trials):
        weights = normalize_weight_values(rng.dirichlet(np.ones(len(MODEL_ORDER))).tolist())
        pred = weighted_average_predictions(class_val_preds, weights)
        score = classification_logloss(y_val, pred)
        if score < best_score:
            best_score = score
            best_weights = weights
    return best_weights, best_score, False


def count_validation_selected_trades(val: pl.DataFrame, prediction_col: str, pred: np.ndarray) -> int:
    frame = val.select("skew_z").with_columns(pl.Series("_optuna_pred", pred))
    if prediction_col == "p_good":
        return int(frame.filter((pl.col("skew_z") >= 1.0) & (pl.col("_optuna_pred") >= 0.60)).height)
    if prediction_col == "p_vol":
        return int(frame.filter((pl.col("skew_z") >= 1.0) & (pl.col("_optuna_pred") <= 0.60)).height)
    return int(frame.height)


def suggest_hyperparameters(trial, model_name: str) -> Dict:
    if model_name == "RF":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=100),
            "max_depth": trial.suggest_int("max_depth", 2, 10),
            "subsample": trial.suggest_float("subsample", 0.50, 1.00),
            "colsample_bynode": trial.suggest_float("colsample_bynode", 0.50, 1.00),
        }
    if model_name == "GBR":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.20, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "subsample": trial.suggest_float("subsample", 0.50, 1.00),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.50, 1.00),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 0.10),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 0.10),
        }
    if model_name == "Dart":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.20, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "subsample": trial.suggest_float("subsample", 0.50, 1.00),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.50, 1.00),
            "rate_drop": trial.suggest_float("rate_drop", 0.01, 0.30),
            "skip_drop": trial.suggest_float("skip_drop", 0.0, 0.50),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 0.10),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 0.10),
        }
    if model_name == "FFN":
        layer_choice = trial.suggest_categorical("hidden_layer_sizes", ["32", "64", "128", "64,32", "128,64", "128,64,32"])
        layers = tuple(int(item) for item in layer_choice.split(","))
        return {
            "hidden_layer_sizes": layers,
            "dropout": trial.suggest_float("dropout", 0.0, 0.50),
            "learning_rate": trial.suggest_float("learning_rate", 0.0005, 0.02, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 0.0, 0.10),
            "max_epochs": trial.suggest_categorical("max_epochs", [8, 16, 32]),
            "batch_size": trial.suggest_categorical("batch_size", [512, 1024, 2048, 4096]),
        }
    raise ValueError(model_name)


def run_single_hyperparameter_search(
    train: pl.DataFrame,
    val: pl.DataFrame,
    target_col: str,
    feature_cols: List[str],
    model_name: str,
    device: str,
    n_trials: int,
    seed: int,
) -> Tuple[List[Dict], Dict]:
    if optuna is None:
        raise ImportError("Optuna is required for hyperparameter search.")
    x_train = to_numpy(train, feature_cols)
    y_train = target_numpy(train, target_col)
    x_val = to_numpy(val, feature_cols)
    y_val = target_numpy(val, target_col)
    trial_rows = []

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)

    def objective(trial) -> float:
        params = suggest_hyperparameters(trial, model_name)
        try:
            model = build_model(model_name, "classification", params, device, random_state=seed + trial.number)
            model.fit(x_train, y_train)
            pred = predict_score(model, "classification", x_val)
            score = classification_logloss(y_val, pred)
            auc = float(roc_auc_score(y_val, pred)) if len(np.unique(y_val)) == 2 else np.nan
            acc = float(accuracy_score(y_val, (pred >= 0.5).astype(int)))
            status = "ok"
            error = ""
        except Exception as exc:  # pragma: no cover - model/library failures are logged as failed trials
            score = 1e6
            auc = np.nan
            acc = np.nan
            status = "failed"
            error = repr(exc)
        trial.set_user_attr("params_json", json.dumps(params, sort_keys=True, default=str))
        trial.set_user_attr("auc", auc)
        trial.set_user_attr("accuracy", acc)
        trial.set_user_attr("status", status)
        trial.set_user_attr("error", error)
        return score

    study.optimize(objective, n_trials=max(int(n_trials), 1), show_progress_bar=False)
    for trial in study.trials:
        trial_rows.append(
            {
                "trial_number": trial.number,
                "value_logloss": float(trial.value) if trial.value is not None else np.nan,
                "auc": trial.user_attrs.get("auc", np.nan),
                "accuracy": trial.user_attrs.get("accuracy", np.nan),
                "status": trial.user_attrs.get("status", ""),
                "params_json": trial.user_attrs.get("params_json", "{}"),
                "error": trial.user_attrs.get("error", ""),
            }
        )
    best = study.best_trial
    best_row = {
        "best_trial_number": best.number,
        "best_logloss": float(best.value),
        "best_auc": best.user_attrs.get("auc", np.nan),
        "best_accuracy": best.user_attrs.get("accuracy", np.nan),
        "best_params_json": best.user_attrs.get("params_json", "{}"),
        "n_trials": len(study.trials),
    }
    return trial_rows, best_row


def fit_nen_simplified(train: pl.DataFrame, val: pl.DataFrame, test: pl.DataFrame, target_col: str, task: str, top_k: int, device: str) -> Tuple[np.ndarray, Dict[str, List[Dict]]]:
    pred, _, _, selected = fit_nen_simplified_with_features(train, val, test, target_col, FEATURE_COLUMNS, task, top_k, device)
    return pred, selected


def fit_nen_simplified_with_features(
    train: pl.DataFrame,
    val: pl.DataFrame,
    test: pl.DataFrame,
    target_col: str,
    feature_cols: List[str],
    task: str,
    top_k: int,
    device: str,
    model_param_overrides: Optional[Dict[str, List[Dict]]] = None,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, List[Dict]]]:
    x_train = to_numpy(train, feature_cols)
    y_train = target_numpy(train, target_col)
    x_val = to_numpy(val, feature_cols)
    y_val = target_numpy(val, target_col)
    x_test = to_numpy(test, feature_cols)
    x_train_val = np.vstack([x_train, x_val])
    y_train_val = np.concatenate([y_train, y_val])
    selected: Dict[str, List[Dict]] = {}
    class_test_preds = {}
    class_val_preds = {}
    for model_name in MODEL_ORDER:
        candidates = []
        override_params = (model_param_overrides or {}).get(model_name)
        search_grid = override_params if override_params else model_grid(model_name)
        for params in search_grid:
            model = build_model(model_name, task, params, device, random_state=42)
            model.fit(x_train, y_train)
            pred_val = predict_score(model, task, x_val)
            candidates.append((validation_loss(task, y_val, pred_val), params, pred_val))
        candidates.sort(key=lambda item: item[0])
        selected_candidates = candidates[:top_k]
        selected[model_name] = [params for _, params, _ in selected_candidates]
        val_preds = []
        test_preds = []
        for _, params, pred_val_train_only in selected_candidates:
            val_preds.append(pred_val_train_only)
            model = build_model(model_name, task, params, device, random_state=42)
            model.fit(x_train_val, y_train_val)
            test_preds.append(predict_score(model, task, x_test))
        class_val_preds[model_name] = np.mean(np.column_stack(val_preds), axis=1)
        class_test_preds[model_name] = np.mean(np.column_stack(test_preds), axis=1)
    nen_pred = np.mean(np.column_stack([class_test_preds[name] for name in MODEL_ORDER]), axis=1)
    return nen_pred, class_test_preds, class_val_preds, selected


def make_splits(df: pl.DataFrame, test_start_year: int, test_end_year: Optional[int]) -> List[SplitSpec]:
    max_year = int(df.select(pl.col("Date").dt.year().max()).item()) if test_end_year is None else test_end_year
    specs = []
    for test_year in range(test_start_year, max_year + 1):
        val_end = test_year - 1
        val_start = val_end - 1
        train_end = val_start - 1
        if train_end < 2006:
            continue
        specs.append(SplitSpec(test_year, 2002, train_end, val_start, val_end, test_year))
    return specs


def filter_years(df: pl.DataFrame, start_year: int, end_year: int) -> pl.DataFrame:
    year = pl.col("Date").dt.year()
    return df.filter((year >= start_year) & (year <= end_year))


def run_walk_forward(df: pl.DataFrame, target_col: str, task: str, output_dir: Path, top_k: int, device: str) -> None:
    specs = make_splits(df, 2009, None)
    pl.DataFrame([s.__dict__ for s in specs]).write_csv(output_dir / "splits_config.csv")
    metric_rows = []
    pred_frames = []
    for spec in specs:
        train = filter_years(df, spec.train_start_year, spec.train_end_year).drop_nulls([target_col])
        val = filter_years(df, spec.val_start_year, spec.val_end_year).drop_nulls([target_col])
        test = df.filter(pl.col("Date").dt.year() == spec.test_year).drop_nulls([target_col])
        if train.is_empty() or val.is_empty() or test.is_empty():
            continue
        pred, selected = fit_nen_simplified(train, val, test, target_col, task, top_k, device)
        y_test = target_numpy(test, target_col)
        if task == "classification":
            metric = {"accuracy": float(accuracy_score(y_test, (pred >= 0.5).astype(int)))}
            if len(np.unique(y_test)) == 2:
                metric["roc_auc"] = float(roc_auc_score(y_test, pred))
        else:
            metric = {"rmse": float(mean_squared_error(y_test, pred, squared=False))}
        metric_rows.append({"test_year": spec.test_year, "test_rows": test.height, "selected_params_json": json.dumps(selected, sort_keys=True), **metric})
        pred_frames.append(
            test.select("Date", "expiration_date", "K", target_col).with_columns(
                pl.lit(spec.test_year).alias("test_year"),
                pl.Series("nen_pred", pred),
            )
        )
    pl.DataFrame(metric_rows).write_csv(output_dir / "oos_metrics_by_year.csv")
    if pred_frames:
        pl.concat(pred_frames, how="vertical").write_csv(output_dir / "test_predictions.csv")


def write_coverage(df: pl.DataFrame, output_dir: Path) -> None:
    rows = [{"predictor": col, "non_null": int(df.select(pl.col(col).is_not_null().sum()).item()), "coverage": float(df.select(pl.col(col).is_not_null().mean()).item())} for col in FEATURE_COLUMNS]
    pl.DataFrame(rows).write_csv(output_dir / "predictor_coverage.csv")


def add_market_regime_features(df: pl.DataFrame) -> pl.DataFrame:
    daily = (
        df.group_by("Date")
        .agg(pl.first("S0").alias("daily_S0"))
        .sort("Date")
        .with_row_index("date_idx")
        .with_columns(
            (pl.col("daily_S0") / pl.col("daily_S0").shift(1)).log().alias("ret_1d"),
            (pl.col("daily_S0") / pl.col("daily_S0").shift(5)).log().alias("ret_5d"),
            (pl.col("daily_S0") / pl.col("daily_S0").shift(20)).log().alias("ret_20d"),
        )
        .with_columns(
            (pl.col("ret_1d").rolling_std(window_size=5) * np.sqrt(252.0)).alias("realized_vol_5d"),
            (pl.col("ret_1d").rolling_std(window_size=20) * np.sqrt(252.0)).alias("realized_vol_20d"),
            (pl.col("ret_1d").rolling_std(window_size=60) * np.sqrt(252.0)).alias("realized_vol_60d"),
            (pl.col("daily_S0") / pl.col("daily_S0").rolling_max(window_size=20) - 1.0).alias("drawdown_20d"),
            (pl.col("daily_S0") / pl.col("daily_S0").rolling_max(window_size=60) - 1.0).alias("drawdown_60d"),
            pl.col("daily_S0").rolling_mean(window_size=20).alias("MA_20"),
            pl.col("daily_S0").rolling_mean(window_size=60).alias("MA_60"),
        )
        .with_columns(
            (pl.col("MA_20") / pl.col("MA_60") - 1.0).alias("MA_gap_20_60"),
            pl.col("realized_vol_20d").shift(1).rolling_quantile(quantile=0.8, window_size=252).alias("rv20_trailing_80pct"),
        )
        .with_columns(
            (pl.col("realized_vol_20d") > pl.col("rv20_trailing_80pct")).cast(pl.Int8).alias("high_vol_dummy"),
            ((pl.col("ret_20d") < 0) & (pl.col("drawdown_20d") < -0.05)).cast(pl.Int8).alias("bear_regime_dummy"),
        )
    )
    return df.join(
        daily.select(
            "Date",
            "date_idx",
            "ret_1d",
            "ret_5d",
            "ret_20d",
            "realized_vol_5d",
            "realized_vol_20d",
            "realized_vol_60d",
            "drawdown_20d",
            "drawdown_60d",
            "MA_20",
            "MA_60",
            "MA_gap_20_60",
            "high_vol_dummy",
            "bear_regime_dummy",
        ),
        on="Date",
        how="left",
    )


def build_seagull_candidates(features_df: pl.DataFrame) -> pl.DataFrame:
    base = features_df.filter((pl.col("DTE") >= 7) & (pl.col("DTE") <= 30))

    short_put = (
        base.filter(
            (pl.col("moneyness") >= 0.94)
            & (pl.col("moneyness") <= 0.98)
            & (pl.col("p_last") > 0)
            & (pl.col("put_iv") > 0)
            & (pl.col("put_iv") < 3)
        )
        .with_columns((pl.col("moneyness") - 0.96).abs().alias("_leg_gap"))
        .sort(["Date", "expiration_date", "_leg_gap"])
        .group_by(["Date", "expiration_date"], maintain_order=True)
        .agg(
            pl.first("DTE").alias("DTE"),
            pl.first("S0").alias("S0"),
            pl.first("r").alias("r"),
            pl.first("K").alias("short_put_K"),
            pl.first("p_last").alias("short_put_price"),
            pl.first("put_iv").alias("short_put_iv"),
            pl.first("bs_put_delta").alias("short_put_delta"),
            pl.first("bs_gamma").alias("short_put_gamma"),
            pl.first("bs_put_theta").alias("short_put_theta"),
            pl.first("bs_vega").alias("short_put_vega"),
            pl.first("ATM_IV").alias("ATM_IV"),
            pl.first("realized_vol_20d").alias("realized_vol_20d"),
            pl.first("ret_1d").alias("ret_1d"),
            pl.first("ret_5d").alias("ret_5d"),
            pl.first("ret_20d").alias("ret_20d"),
            pl.first("realized_vol_5d").alias("realized_vol_5d"),
            pl.first("realized_vol_60d").alias("realized_vol_60d"),
            pl.first("drawdown_20d").alias("drawdown_20d"),
            pl.first("drawdown_60d").alias("drawdown_60d"),
            pl.first("MA_20").alias("MA_20"),
            pl.first("MA_60").alias("MA_60"),
            pl.first("MA_gap_20_60").alias("MA_gap_20_60"),
            pl.first("high_vol_dummy").alias("high_vol_dummy"),
            pl.first("bear_regime_dummy").alias("bear_regime_dummy"),
        )
    )

    long_call = (
        base.filter(
            (pl.col("moneyness") >= 1.02)
            & (pl.col("moneyness") <= 1.06)
            & (pl.col("c_last") > 0)
            & (pl.col("call_iv") > 0)
            & (pl.col("call_iv") < 3)
        )
        .with_columns((pl.col("moneyness") - 1.04).abs().alias("_leg_gap"))
        .sort(["Date", "expiration_date", "_leg_gap"])
        .group_by(["Date", "expiration_date"], maintain_order=True)
        .agg(
            pl.first("K").alias("long_call_K"),
            pl.first("c_last").alias("long_call_price"),
            pl.first("call_iv").alias("long_call_iv"),
            pl.first("bs_call_delta").alias("long_call_delta"),
            pl.first("bs_gamma").alias("long_call_gamma"),
            pl.first("bs_call_theta").alias("long_call_theta"),
            pl.first("bs_vega").alias("long_call_vega"),
        )
    )

    protective_put = (
        base.filter(
            (pl.col("moneyness") >= 0.90)
            & (pl.col("moneyness") < 0.94)
            & (pl.col("p_last") > 0)
            & (pl.col("put_iv") > 0)
            & (pl.col("put_iv") < 3)
        )
        .with_columns((pl.col("moneyness") - 0.92).abs().alias("_leg_gap"))
        .sort(["Date", "expiration_date", "_leg_gap"])
        .group_by(["Date", "expiration_date"], maintain_order=True)
        .agg(
            pl.first("K").alias("protective_put_K"),
            pl.first("p_last").alias("protective_put_price"),
            pl.first("put_iv").alias("protective_put_iv"),
            pl.first("bs_put_delta").alias("protective_put_delta"),
            pl.first("bs_gamma").alias("protective_put_gamma"),
            pl.first("bs_put_theta").alias("protective_put_theta"),
            pl.first("bs_vega").alias("protective_put_vega"),
        )
    )

    candidates = (
        short_put.join(long_call, on=["Date", "expiration_date"], how="inner")
        .join(protective_put, on=["Date", "expiration_date"], how="inner")
        .filter((pl.col("protective_put_K") < pl.col("short_put_K")) & (pl.col("short_put_K") < pl.col("S0")) & (pl.col("S0") < pl.col("long_call_K")))
        .with_columns(
            (pl.col("DTE") / 365.0).alias("tau"),
            (pl.col("short_put_K") / pl.col("S0") - 1.0).alias("short_put_moneyness"),
            (pl.col("long_call_K") / pl.col("S0") - 1.0).alias("long_call_moneyness"),
            (pl.col("protective_put_K") / pl.col("S0") - 1.0).alias("protective_put_moneyness"),
            (pl.col("short_put_K") - pl.col("protective_put_K")).alias("put_spread_width"),
            (pl.col("short_put_price") - pl.col("long_call_price") - pl.col("protective_put_price")).alias("net_premium"),
        )
        .with_columns(
            (pl.col("put_spread_width") - pl.col("net_premium")).alias("max_loss"),
        )
        .filter((pl.col("put_spread_width") > 0) & (pl.col("max_loss") > 0))
        .with_columns(
            (pl.col("net_premium") / pl.col("put_spread_width")).alias("premium_to_width"),
            (pl.col("short_put_iv") - pl.col("ATM_IV")).alias("put_skew"),
            (pl.col("short_put_iv") - pl.col("long_call_iv")).alias("put_call_iv_gap"),
            (pl.col("protective_put_iv") - pl.col("ATM_IV")).alias("protective_put_skew"),
            (((pl.col("short_put_iv") + pl.col("long_call_iv")) / 2.0) - pl.col("ATM_IV")).alias("smile_curvature"),
            (pl.col("ATM_IV") - pl.col("realized_vol_20d")).alias("IV_RV_spread"),
            (-pl.col("short_put_delta") + pl.col("long_call_delta") + pl.col("protective_put_delta")).alias("strategy_delta"),
            (-pl.col("short_put_gamma") + pl.col("long_call_gamma") + pl.col("protective_put_gamma")).alias("strategy_gamma"),
            (-pl.col("short_put_theta") + pl.col("long_call_theta") + pl.col("protective_put_theta")).alias("strategy_theta"),
            (-pl.col("short_put_vega") + pl.col("long_call_vega") + pl.col("protective_put_vega")).alias("strategy_vega"),
        )
        .sort(["Date", "expiration_date"])
        .with_row_index("trade_id")
    )

    daily_signal = (
        candidates.group_by("Date")
        .agg(pl.mean("put_skew").alias("daily_put_skew"), pl.mean("put_call_iv_gap").alias("daily_put_call_iv_gap"))
        .sort("Date")
        .with_columns(
            pl.col("daily_put_skew").shift(1).rolling_mean(window_size=20).alias("skew_rolling_mean_20d"),
            pl.col("daily_put_skew").shift(1).rolling_std(window_size=20).alias("skew_rolling_std_20d"),
            pl.col("daily_put_call_iv_gap").shift(1).rolling_mean(window_size=20).alias("put_call_gap_rolling_mean_20d"),
            pl.col("daily_put_call_iv_gap").shift(1).rolling_std(window_size=20).alias("put_call_gap_rolling_std_20d"),
        )
        .select("Date", "skew_rolling_mean_20d", "skew_rolling_std_20d", "put_call_gap_rolling_mean_20d", "put_call_gap_rolling_std_20d")
    )
    return candidates.join(daily_signal, on="Date", how="left").with_columns(
        ((pl.col("put_skew") - pl.col("skew_rolling_mean_20d")) / pl.col("skew_rolling_std_20d")).alias("skew_z"),
        ((pl.col("put_call_iv_gap") - pl.col("put_call_gap_rolling_mean_20d")) / pl.col("put_call_gap_rolling_std_20d")).alias("put_call_gap_z"),
    )


def add_seagull_return_target(candidates: pl.DataFrame, features_df: pl.DataFrame, horizon_days: int = 5) -> Tuple[pl.DataFrame, Dict[str, float]]:
    dates = features_df.select("Date").unique().sort("Date").with_row_index("date_idx")
    exit_dates = dates.select((pl.col("date_idx") - horizon_days).alias("date_idx"), pl.col("Date").alias("exit_date"))
    with_exit = candidates.join(dates, on="Date", how="left").join(exit_dates, on="date_idx", how="left")

    put_prices = features_df.select("Date", "expiration_date", "K", "p_last")
    call_prices = features_df.select("Date", "expiration_date", "K", "c_last")
    out = (
        with_exit.join(
            put_prices.rename({"Date": "exit_date", "K": "short_put_K", "p_last": "exit_short_put_price"}),
            on=["exit_date", "expiration_date", "short_put_K"],
            how="left",
        )
        .join(
            call_prices.rename({"Date": "exit_date", "K": "long_call_K", "c_last": "exit_long_call_price"}),
            on=["exit_date", "expiration_date", "long_call_K"],
            how="left",
        )
        .join(
            put_prices.rename({"Date": "exit_date", "K": "protective_put_K", "p_last": "exit_protective_put_price"}),
            on=["exit_date", "expiration_date", "protective_put_K"],
            how="left",
        )
        .with_columns((pl.col("exit_date") <= pl.col("expiration_date")).alias("_exit_before_expiration"))
        .with_columns(
            (pl.col("exit_short_put_price") - pl.col("exit_long_call_price") - pl.col("exit_protective_put_price")).alias("exit_cost")
        )
        .with_columns(
            (pl.col("net_premium") - pl.col("exit_cost")).alias("trade_pnl"),
        )
        .with_columns(
            (pl.col("trade_pnl") / pl.col("max_loss")).alias("trade_return_on_risk"),
            (pl.col("trade_pnl") > 0).cast(pl.Int8).alias("y_return_positive"),
        )
        .with_columns((pl.col("trade_return_on_risk") > 0).cast(pl.Int8).alias("y_good_trade"))
    )
    valid = out.filter(
        pl.col("_exit_before_expiration")
        & pl.col("exit_short_put_price").is_not_null()
        & pl.col("exit_long_call_price").is_not_null()
        & pl.col("exit_protective_put_price").is_not_null()
        & pl.col("exit_cost").is_not_null()
    )
    stats = {
        "return_target_total_candidates": float(candidates.height),
        "return_target_valid": float(valid.height),
        "return_target_dropped": float(candidates.height - valid.height),
        "return_target_coverage": float(valid.height / candidates.height) if candidates.height else 0.0,
    }
    return valid.drop("_exit_before_expiration"), stats


def add_future_vol_targets(df: pl.DataFrame, features_df: pl.DataFrame) -> pl.DataFrame:
    daily = features_df.group_by("Date").agg(pl.first("S0").alias("daily_S0")).sort("Date").with_row_index("date_idx")
    daily = daily.with_columns((pl.col("daily_S0") / pl.col("daily_S0").shift(1)).log().alias("daily_log_return"))
    future_frames = []
    for horizon in [5, 20]:
        shifted = pl.concat(
            [
                daily.select((pl.col("date_idx") - offset).alias("date_idx"), pl.col("daily_log_return").alias("future_ret"))
                for offset in range(1, horizon + 1)
            ],
            how="vertical",
        )
        future_rv = (
            shifted.group_by("date_idx")
            .agg((pl.std("future_ret") * np.sqrt(252.0)).alias(f"future_RV_{horizon}d"), pl.len().alias(f"future_RV_{horizon}d_obs"))
            .filter(pl.col(f"future_RV_{horizon}d_obs") >= horizon)
        )
        future_frames.append(future_rv)
    future = daily.select("Date", "date_idx")
    for frame in future_frames:
        future = future.join(frame, on="date_idx", how="left")
    return (
        df.join(future.drop("date_idx"), on="Date", how="left")
        .with_columns(
            pl.col("ATM_IV").pow(2).alias("implied_variance"),
            pl.col("future_RV_20d").pow(2).alias("future_realized_variance_20d"),
            pl.col("future_RV_5d").pow(2).alias("future_realized_variance_5d"),
        )
        .with_columns(
            (pl.col("future_realized_variance_20d") - pl.col("implied_variance")).alias("vol_gap_target_20d"),
            (pl.col("implied_variance") - pl.col("future_realized_variance_20d")).alias("vrp_proxy_20d"),
            (pl.col("future_realized_variance_20d") > pl.col("implied_variance")).cast(pl.Int8).alias("y_future_vol_above_iv"),
            (pl.col("future_realized_variance_5d") > pl.col("implied_variance")).cast(pl.Int8).alias("y_future_vol_above_iv_5d"),
        )
    )


def write_seagull_feature_coverage(df: pl.DataFrame, output_dir: Path) -> None:
    cols = sorted(set(SEAGULL_RETURN_FEATURES + SEAGULL_VOL_FEATURES + ["y_good_trade", "y_future_vol_above_iv", "trade_pnl", "trade_return_on_risk"]))
    rows = []
    for col in cols:
        if col not in df.columns:
            rows.append({"column": col, "non_null": 0, "coverage": 0.0})
        else:
            rows.append({"column": col, "non_null": int(df.select(pl.col(col).is_not_null().sum()).item()), "coverage": float(df.select(pl.col(col).is_not_null().mean()).item())})
    pl.DataFrame(rows).write_csv(output_dir / "txo_seagull_feature_coverage.csv")


def clean_previous_seagull_outputs(output_dir: Path) -> None:
    stale_files = [
        "txo_return_model_oos_predictions.csv",
        "txo_return_model_oos_metrics.csv",
        "txo_vol_model_oos_predictions.csv",
        "txo_vol_model_oos_metrics.csv",
        "txo_seagull_combined_oos_predictions.csv",
        "oos_predictions_with_simple_and_optuna.csv",
        "optuna_weight_log.csv",
        "txo_seagull_backtest_results.csv",
        "txo_seagull_backtest_summary.txt",
        "txo_dynamic_vol_sizing_trades.csv",
        "txo_seagull_equity_curves_simple_vs_optuna.png",
        "txo_ml_training_dataset_audit.csv",
        "txo_ml_training_dataset_audit.txt",
    ]
    removed = []
    for name in stale_files:
        path = output_dir / name
        if path.exists():
            path.unlink()
            removed.append(name)
    if removed:
        print(f"Removed stale ML/backtest outputs: {', '.join(removed)}")


def model_dataset_summary(df: pl.DataFrame, model_type: str, target_col: str, feature_cols: List[str]) -> Dict[str, float | int | str]:
    if df.is_empty():
        return {
            "model_type": model_type,
            "target_col": target_col,
            "rows": 0,
            "min_date": "",
            "max_date": "",
            "positive_count": 0,
            "negative_count": 0,
            "positive_rate": np.nan,
            "available_features": 0,
            "missing_features": "",
            "walk_forward_windows": 0,
            "first_test_year": "",
            "last_test_year": "",
        }
    available_features = [col for col in feature_cols if col in df.columns]
    missing_features = [col for col in feature_cols if col not in df.columns]
    specs = make_rolling_year_splits(df.drop_nulls([target_col]), 8, 2, 1)
    positives = int(df.select(pl.col(target_col).sum()).item() or 0)
    rows = int(df.height)
    return {
        "model_type": model_type,
        "target_col": target_col,
        "rows": rows,
        "min_date": str(df.select(pl.col("Date").min()).item()),
        "max_date": str(df.select(pl.col("Date").max()).item()),
        "positive_count": positives,
        "negative_count": rows - positives,
        "positive_rate": positives / rows if rows else np.nan,
        "available_features": len(available_features),
        "missing_features": ",".join(missing_features),
        "walk_forward_windows": len(specs),
        "first_test_year": specs[0].test_year if specs else "",
        "last_test_year": specs[-1].test_year if specs else "",
    }


def write_ml_training_dataset_audit(return_df: pl.DataFrame, vol_df: pl.DataFrame, output_dir: Path) -> None:
    rows = [
        model_dataset_summary(return_df, "return", "y_good_trade", SEAGULL_RETURN_FEATURES),
        model_dataset_summary(vol_df, "volatility", "y_future_vol_above_iv", SEAGULL_VOL_FEATURES),
    ]
    audit = pl.DataFrame(rows)
    audit.write_csv(output_dir / "txo_ml_training_dataset_audit.csv")
    lines = ["TXO Seagull ML Training Dataset Audit", ""]
    for row in rows:
        lines.extend(
            [
                f"{row['model_type']} model:",
                f"  target={row['target_col']}",
                f"  rows={row['rows']}",
                f"  date_range={row['min_date']} to {row['max_date']}",
                f"  positive_count={row['positive_count']}, negative_count={row['negative_count']}, positive_rate={row['positive_rate']:.4f}",
                f"  walk_forward_windows={row['walk_forward_windows']}, test_years={row['first_test_year']} to {row['last_test_year']}",
                f"  available_features={row['available_features']}, missing_features={row['missing_features'] or 'none'}",
                "",
            ]
        )
    (output_dir / "txo_ml_training_dataset_audit.txt").write_text("\n".join(lines), encoding="utf-8")
    print("ML training dataset audit:")
    for row in rows:
        print(
            f"  {row['model_type']}: rows={row['rows']}, target={row['target_col']}, "
            f"positive_rate={row['positive_rate']:.4f}, windows={row['walk_forward_windows']} "
            f"({row['first_test_year']}-{row['last_test_year']})"
        )


def make_rolling_year_splits(df: pl.DataFrame, initial_train_years: int = 8, validation_years: int = 2, test_years: int = 1) -> List[SplitSpec]:
    years = df.select(pl.col("Date").dt.year().alias("year")).unique().sort("year")["year"].to_list()
    if not years:
        return []
    first_year = int(min(years))
    last_year = int(max(years))
    specs = []
    train_start = first_year
    while True:
        train_end = train_start + initial_train_years - 1
        val_start = train_end + 1
        val_end = val_start + validation_years - 1
        test_year = val_end + 1
        if test_year + test_years - 1 > last_year:
            break
        specs.append(SplitSpec(test_year, train_start, train_end, val_start, val_end, test_year))
        train_start += 1
    return specs


def classification_metric_dict(y_true: np.ndarray, pred: np.ndarray, prefix: str = "") -> Dict[str, float]:
    out = {f"{prefix}accuracy": float(accuracy_score(y_true, (pred >= 0.5).astype(int)))}
    if len(np.unique(y_true)) == 2:
        clipped = np.clip(pred, 1e-6, 1 - 1e-6)
        out[f"{prefix}auc"] = float(roc_auc_score(y_true, pred))
        out[f"{prefix}logloss"] = float(log_loss(y_true, clipped))
    else:
        out[f"{prefix}auc"] = np.nan
        out[f"{prefix}logloss"] = np.nan
    return out


def run_walk_forward_classifier(
    df: pl.DataFrame,
    target_col: str,
    feature_cols: List[str],
    prediction_col: str,
    output_path: Path,
    metric_output_path: Path,
    top_k: int,
    device: str,
    optuna_trials: int,
    initial_train_years: int = 8,
    validation_years: int = 2,
    hyperparameter_overrides: Optional[Dict[Tuple[str, int, str], List[Dict]]] = None,
) -> Tuple[pl.DataFrame, pl.DataFrame]:
    specs = make_rolling_year_splits(df.drop_nulls([target_col]), initial_train_years, validation_years, 1)
    print(f"walk-forward windows for {prediction_col}: {len(specs)}")
    for spec in specs[:3]:
        print(f"  split {spec.split_id}: train {spec.train_start_year}-{spec.train_end_year}, val {spec.val_start_year}-{spec.val_end_year}, test {spec.test_year}")
    if len(specs) > 3:
        print("  ...")

    pred_frames = []
    metric_rows = []
    weight_rows = []
    for spec in specs:
        train = filter_years(df, spec.train_start_year, spec.train_end_year).drop_nulls([target_col])
        val = filter_years(df, spec.val_start_year, spec.val_end_year).drop_nulls([target_col])
        test = df.filter(pl.col("Date").dt.year() == spec.test_year).drop_nulls([target_col])
        if train.is_empty() or val.is_empty() or test.is_empty():
            continue

        model_type = "return" if prediction_col == "p_good" else "volatility"
        override_for_window = {
            model_name: params
            for (override_model_type, override_test_year, model_name), params in (hyperparameter_overrides or {}).items()
            if override_model_type == model_type and override_test_year == int(spec.test_year)
        }
        if override_for_window:
            print(
                f"  using Optuna hyperparameters for {prediction_col} test_year={spec.test_year}: "
                f"{', '.join(sorted(override_for_window.keys()))}"
            )
        simple_pred, class_test_preds, class_val_preds, selected = fit_nen_simplified_with_features(
            train,
            val,
            test,
            target_col,
            feature_cols,
            "classification",
            top_k,
            device,
            override_for_window,
        )
        y_val = target_numpy(val, target_col)
        y_test = target_numpy(test, target_col)
        optuna_weights, valid_score, used_optuna = optimize_ensemble_weights(
            y_val,
            class_val_preds,
            n_trials=optuna_trials,
            seed=42 + int(spec.split_id),
        )
        optuna_pred = weighted_average_predictions(class_test_preds, optuna_weights)
        valid_optuna_pred = weighted_average_predictions(class_val_preds, optuna_weights)
        valid_selected_trades = count_validation_selected_trades(val, prediction_col, valid_optuna_pred)
        row = {
            "window_id": spec.split_id,
            "test_year": spec.test_year,
            "train_start_year": spec.train_start_year,
            "train_end_year": spec.train_end_year,
            "val_start_year": spec.val_start_year,
            "val_end_year": spec.val_end_year,
            "test_rows": test.height,
            "selected_params_json": json.dumps(selected, sort_keys=True),
        }
        row.update(classification_metric_dict(y_test, simple_pred, "SimpleNEn_"))
        row.update(classification_metric_dict(y_test, optuna_pred, "OptunaNEn_"))
        for model_name, model_pred in class_test_preds.items():
            row.update(classification_metric_dict(y_test, model_pred, f"{model_name}_"))
        metric_rows.append(row)
        weight_rows.append(
            {
                "window_id": spec.split_id,
                "train_start": spec.train_start_year,
                "train_end": spec.train_end_year,
                "valid_start": spec.val_start_year,
                "valid_end": spec.val_end_year,
                "test_start": spec.test_year,
                "test_end": spec.test_year,
                "model_type": model_type,
                "objective": "validation_logloss",
                "w_rf": optuna_weights["RF"],
                "w_gbr": optuna_weights["GBR"],
                "w_dart": optuna_weights["Dart"],
                "w_ffn": optuna_weights["FFN"],
                "valid_score": valid_score,
                "valid_selected_trades": valid_selected_trades,
                "n_trials": int(optuna_trials),
                "used_optuna": used_optuna,
            }
        )

        base_cols = [
            "trade_id",
            "Date",
            "expiration_date",
            "DTE",
            "S0",
            "short_put_K",
            "long_call_K",
            "protective_put_K",
            "short_put_price",
            "long_call_price",
            "protective_put_price",
            "put_spread_width",
            "net_premium",
            "max_loss",
            "skew_z",
            "exit_short_put_price",
            "exit_long_call_price",
            "exit_protective_put_price",
            "exit_cost",
            "trade_pnl",
            "trade_return_on_risk",
            "y_good_trade",
            "y_future_vol_above_iv",
        ]
        pred_frame = test.select([col for col in base_cols if col in test.columns]).with_columns(
            pl.lit(spec.test_year).alias("test_year"),
            pl.lit(spec.split_id).alias("walk_forward_window_id"),
            pl.Series(f"{prediction_col}_simple", simple_pred),
            pl.Series(f"{prediction_col}_optuna", optuna_pred),
        )
        for model_name, model_pred in class_test_preds.items():
            pred_frame = pred_frame.with_columns(pl.Series(f"{prediction_col}_{model_name}", model_pred))
        pred_frames.append(pred_frame)

    metrics = pl.DataFrame(metric_rows)
    metrics.write_csv(metric_output_path)
    if metric_rows:
        for row in metric_rows:
            print(
                f"{prediction_col} {int(row['test_year'])}: "
                f"Simple AUC={row.get('SimpleNEn_auc', np.nan):.4f}, "
                f"accuracy={row.get('SimpleNEn_accuracy', np.nan):.4f}, "
                f"logloss={row.get('SimpleNEn_logloss', np.nan):.4f}; "
                f"Optuna AUC={row.get('OptunaNEn_auc', np.nan):.4f}, "
                f"accuracy={row.get('OptunaNEn_accuracy', np.nan):.4f}, "
                f"logloss={row.get('OptunaNEn_logloss', np.nan):.4f}"
            )
        print(f"{prediction_col} average OOS model metrics:")
        for model_name in ["RF", "GBR", "Dart", "FFN", "SimpleNEn", "OptunaNEn"]:
            auc_col = f"{model_name}_auc"
            acc_col = f"{model_name}_accuracy"
            loss_col = f"{model_name}_logloss"
            if auc_col in metrics.columns:
                avg_auc = metrics.select(pl.col(auc_col).mean()).item()
                avg_acc = metrics.select(pl.col(acc_col).mean()).item()
                avg_loss = metrics.select(pl.col(loss_col).mean()).item()
                print(f"  {model_name}: AUC={avg_auc:.4f}, accuracy={avg_acc:.4f}, logloss={avg_loss:.4f}")
    out = pl.concat(pred_frames, how="vertical") if pred_frames else pl.DataFrame()
    weights_out = pl.DataFrame(weight_rows)
    out.write_csv(output_path)
    return out, weights_out


def parse_hparam_test_years(value: str, available_specs: List[SplitSpec]) -> List[int]:
    if value.strip().lower() == "all":
        return [spec.test_year for spec in available_specs]
    years = []
    for item in value.split(","):
        item = item.strip()
        if item:
            years.append(int(item))
    return years


def plot_hyperparameter_search_results(results: pl.DataFrame, best: pl.DataFrame, output_png: Path) -> None:
    if plt is None:
        print("matplotlib is not available; skipped hyperparameter search plot.")
        return
    if results.is_empty() or best.is_empty():
        print("No hyperparameter search rows to plot.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Optuna Hyperparameter Search Results", fontsize=13)

    best_sorted = best.sort(["model_type", "model_name", "test_year"])
    labels = [
        f"{row['model_type']}-{row['model_name']}-{int(row['test_year'])}"
        for row in best_sorted.select(["model_type", "model_name", "test_year"]).to_dicts()
    ]
    best_values = best_sorted["best_logloss"].to_list()
    axes[0].bar(range(len(labels)), best_values, color="#4c78a8")
    axes[0].set_title("Best validation logloss")
    axes[0].set_ylabel("Logloss")
    axes[0].set_xticks(range(len(labels)))
    axes[0].set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    axes[0].grid(True, axis="y", alpha=0.25)

    for group in results.partition_by(["model_type", "model_name", "test_year"], as_dict=False):
        if group.is_empty():
            continue
        first = group.row(0, named=True)
        label = f"{first['model_type']}-{first['model_name']}-{int(first['test_year'])}"
        plot_df = group.sort("trial_number")
        axes[1].plot(plot_df["trial_number"].to_list(), plot_df["value_logloss"].to_list(), marker="o", linewidth=1.2, label=label)
    axes[1].set_title("Trial validation logloss")
    axes[1].set_xlabel("Trial")
    axes[1].set_ylabel("Logloss")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=7, loc="best")

    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    fig.savefig(output_png, dpi=160)
    plt.close(fig)
    print(f"Wrote hyperparameter search plot: {output_png.resolve()}")


def run_hyperparameter_search_report(
    full: pl.DataFrame,
    output_dir: Path,
    device: str,
    n_trials: int,
    model_types: str,
    test_years_arg: str,
) -> None:
    if optuna is None:
        raise ImportError("Optuna is required for --run-hyperparameter-search.")
    tasks = []
    if model_types in {"return", "both"}:
        tasks.append(("return", "y_good_trade", SEAGULL_RETURN_FEATURES))
    if model_types in {"volatility", "both"}:
        tasks.append(("volatility", "y_future_vol_above_iv", SEAGULL_VOL_FEATURES))

    all_trial_rows = []
    best_rows = []
    for model_type, target_col, feature_cols in tasks:
        df = full.drop_nulls([target_col])
        specs = make_rolling_year_splits(df, 8, 2, 1)
        selected_years = set(parse_hparam_test_years(test_years_arg, specs))
        specs = [spec for spec in specs if spec.test_year in selected_years]
        print(f"hyperparameter search {model_type}: windows={len(specs)}, trials/model/window={n_trials}")
        for spec in specs:
            train = filter_years(df, spec.train_start_year, spec.train_end_year).drop_nulls([target_col])
            val = filter_years(df, spec.val_start_year, spec.val_end_year).drop_nulls([target_col])
            if train.is_empty() or val.is_empty():
                continue
            for model_name in MODEL_ORDER:
                print(
                    f"  {model_type} {model_name} test_year={spec.test_year}: "
                    f"train={spec.train_start_year}-{spec.train_end_year}, val={spec.val_start_year}-{spec.val_end_year}"
                )
                trial_rows, best_row = run_single_hyperparameter_search(
                    train,
                    val,
                    target_col,
                    feature_cols,
                    model_name,
                    device,
                    n_trials,
                    seed=1000 + int(spec.test_year),
                )
                for row in trial_rows:
                    row.update(
                        {
                            "model_type": model_type,
                            "model_name": model_name,
                            "target_col": target_col,
                            "test_year": spec.test_year,
                            "train_start": spec.train_start_year,
                            "train_end": spec.train_end_year,
                            "valid_start": spec.val_start_year,
                            "valid_end": spec.val_end_year,
                        }
                    )
                best_row.update(
                    {
                        "model_type": model_type,
                        "model_name": model_name,
                        "target_col": target_col,
                        "test_year": spec.test_year,
                        "train_start": spec.train_start_year,
                        "train_end": spec.train_end_year,
                        "valid_start": spec.val_start_year,
                        "valid_end": spec.val_end_year,
                    }
                )
                all_trial_rows.extend(trial_rows)
                best_rows.append(best_row)

    results = pl.DataFrame(all_trial_rows)
    best = pl.DataFrame(best_rows)
    results_path = output_dir / "txo_optuna_hyperparameter_search_trials.csv"
    best_path = output_dir / "txo_optuna_hyperparameter_search_best.csv"
    results.write_csv(results_path)
    best.write_csv(best_path)
    plot_hyperparameter_search_results(results, best, output_dir / "txo_optuna_hyperparameter_search_results.png")
    print(f"Wrote hyperparameter search trials: {results_path.resolve()}")
    print(f"Wrote hyperparameter search best params: {best_path.resolve()}")


def combine_oos_predictions(return_pred: pl.DataFrame, vol_pred: pl.DataFrame, output_path: Path, simple_optuna_path: Path) -> pl.DataFrame:
    vol_cols = [
        "trade_id",
        "p_vol_simple",
        "p_vol_optuna",
        "p_vol_RF",
        "p_vol_GBR",
        "p_vol_Dart",
        "p_vol_FFN",
    ]
    available_vol_cols = [col for col in vol_cols if col in vol_pred.columns]
    combined = return_pred.join(vol_pred.select(available_vol_cols), on="trade_id", how="left")
    combined.write_csv(output_path)
    required = [
        "Date",
        "expiration_date",
        "trade_return_on_risk",
        "skew_z",
        "p_good_simple",
        "p_vol_simple",
        "p_good_optuna",
        "p_vol_optuna",
        "walk_forward_window_id",
    ]
    if all(col in combined.columns for col in required + ["protective_put_K", "short_put_K", "long_call_K"]):
        combined.select(
            [
                "Date",
                "expiration_date",
                pl.col("protective_put_K").alias("K0"),
                pl.col("short_put_K").alias("K1"),
                pl.col("long_call_K").alias("K2"),
                "trade_return_on_risk",
                "skew_z",
                "p_good_simple",
                "p_vol_simple",
                "p_good_optuna",
                "p_vol_optuna",
                "walk_forward_window_id",
            ]
        ).write_csv(simple_optuna_path)
    return combined


def max_drawdown_from_returns(daily_returns: pl.DataFrame) -> float:
    if daily_returns.is_empty():
        return np.nan
    curve = daily_returns.sort("Date").with_columns(pl.col("daily_return").cum_sum().alias("equity")).with_columns(pl.col("equity").cum_max().alias("peak")).with_columns((pl.col("equity") - pl.col("peak")).alias("drawdown"))
    return float(curve.select(pl.col("drawdown").min()).item())


def build_capital_curve(trades: pl.DataFrame, risk_per_trade: float, initial_capital: float = 1_000_000.0) -> pl.DataFrame:
    if trades.is_empty():
        return pl.DataFrame(
            {
                "Date": [],
                "daily_return": [],
                "equity": [],
                "peak": [],
                "drawdown_pct": [],
                "daily_capital_pnl": [],
            }
        )
    daily = (
        trades.group_by("Date")
        .agg(
            (pl.col("trade_return_on_risk") * risk_per_trade).sum().alias("daily_return"),
            pl.len().alias("daily_trade_count"),
        )
        .sort("Date")
        .with_columns((1.0 + pl.col("daily_return")).cum_prod().alias("growth"))
        .with_columns((pl.lit(initial_capital) * pl.col("growth")).alias("equity"))
        .with_columns(pl.col("equity").shift(1).fill_null(initial_capital).alias("start_equity"))
        .with_columns((pl.col("equity") - pl.col("start_equity")).alias("daily_capital_pnl"))
        .with_columns(pl.col("equity").cum_max().alias("peak"))
        .with_columns((pl.col("equity") / pl.col("peak") - 1.0).alias("drawdown_pct"))
    )
    return daily


def add_trade_capital_pnl(trades: pl.DataFrame, risk_per_trade: float, initial_capital: float = 1_000_000.0) -> pl.DataFrame:
    if trades.is_empty():
        return trades.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("risk_budget"),
            pl.lit(None, dtype=pl.Float64).alias("capital_pnl"),
        )
    curve = build_capital_curve(trades, risk_per_trade, initial_capital).select("Date", "start_equity")
    return trades.join(curve, on="Date", how="left").with_columns(
        (pl.col("start_equity") * risk_per_trade).alias("risk_budget"),
        (pl.col("trade_return_on_risk") * pl.col("start_equity") * risk_per_trade).alias("capital_pnl"),
    )


def summarize_strategy(trades: pl.DataFrame, version: str, risk_per_trade: float, initial_capital: float = 1_000_000.0) -> Dict[str, float | str]:
    if trades.is_empty():
        return {
            "strategy_version": version,
            "initial_capital": initial_capital,
            "risk_per_trade": risk_per_trade,
            "ending_equity": initial_capital,
            "total_return": 0.0,
            "annualized_return": np.nan,
            "annualized_volatility": np.nan,
            "sharpe_ratio": np.nan,
            "max_drawdown": np.nan,
            "win_rate": np.nan,
            "average_pnl_per_trade": np.nan,
            "median_pnl_per_trade": np.nan,
            "profit_factor": np.nan,
            "trade_count": 0,
            "average_return_on_risk": np.nan,
            "median_return_on_risk": np.nan,
            "AverageReturn": np.nan,
            "MedianReturn": np.nan,
            "worst_trade": np.nan,
            "best_trade": np.nan,
            "average_capital_pnl_per_trade": np.nan,
            "median_capital_pnl_per_trade": np.nan,
            "worst_capital_trade": np.nan,
            "best_capital_trade": np.nan,
        }
    capital_trades = add_trade_capital_pnl(trades, risk_per_trade, initial_capital)
    daily = build_capital_curve(trades, risk_per_trade, initial_capital)
    avg_daily = float(daily.select(pl.col("daily_return").mean()).item())
    vol_daily = float(daily.select(pl.col("daily_return").std()).item() or 0.0)
    ending_equity = float(daily.select(pl.col("equity").last()).item())
    total_return = ending_equity / initial_capital - 1.0
    annualized_return = avg_daily * 252.0
    annualized_vol = vol_daily * np.sqrt(252.0)
    gross_profit = float(trades.filter(pl.col("trade_pnl") > 0).select(pl.col("trade_pnl").sum()).item() or 0.0)
    gross_loss = float(trades.filter(pl.col("trade_pnl") < 0).select((-pl.col("trade_pnl")).sum()).item() or 0.0)
    average_return_on_risk = float(trades.select(pl.col("trade_return_on_risk").mean()).item())
    median_return_on_risk = float(trades.select(pl.col("trade_return_on_risk").median()).item())
    return {
        "strategy_version": version,
        "initial_capital": initial_capital,
        "risk_per_trade": risk_per_trade,
        "ending_equity": ending_equity,
        "total_return": total_return,
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_vol,
        "sharpe_ratio": annualized_return / annualized_vol if annualized_vol > 0 else np.nan,
        "max_drawdown": float(daily.select(pl.col("drawdown_pct").min()).item()),
        "win_rate": float(trades.select((pl.col("trade_pnl") > 0).mean()).item()),
        "average_pnl_per_trade": float(trades.select(pl.col("trade_pnl").mean()).item()),
        "median_pnl_per_trade": float(trades.select(pl.col("trade_pnl").median()).item()),
        "profit_factor": gross_profit / gross_loss if gross_loss > 0 else np.nan,
        "trade_count": trades.height,
        "average_return_on_risk": average_return_on_risk,
        "median_return_on_risk": median_return_on_risk,
        "AverageReturn": average_return_on_risk,
        "MedianReturn": median_return_on_risk,
        "worst_trade": float(trades.select(pl.col("trade_pnl").min()).item()),
        "best_trade": float(trades.select(pl.col("trade_pnl").max()).item()),
        "average_capital_pnl_per_trade": float(capital_trades.select(pl.col("capital_pnl").mean()).item()),
        "median_capital_pnl_per_trade": float(capital_trades.select(pl.col("capital_pnl").median()).item()),
        "worst_capital_trade": float(capital_trades.select(pl.col("capital_pnl").min()).item()),
        "best_capital_trade": float(capital_trades.select(pl.col("capital_pnl").max()).item()),
    }


def make_strategy_trade_sets(combined: pl.DataFrame, thresholds: StrategyThresholds) -> Dict[str, pl.DataFrame]:
    dynamic_simple = add_dynamic_vol_sized_returns(
        combined.filter((pl.col("skew_z") >= thresholds.ml_skew) & (pl.col("p_good_simple") >= thresholds.ml_good) & pl.col("p_vol_simple").is_not_null())
    )
    return {
        "A_Baseline_Seagull_Strict": combined.filter(pl.col("skew_z") >= thresholds.baseline_skew),
        "B_ML_Return_Filter_Simple_Loose": combined.filter((pl.col("skew_z") >= thresholds.ml_skew) & (pl.col("p_good_simple") >= thresholds.ml_good)),
        "C_ML_Return_Filter_Plus_Vol_Filter_Simple_Loose": combined.filter((pl.col("skew_z") >= thresholds.ml_skew) & (pl.col("p_good_simple") >= thresholds.ml_good) & (pl.col("p_vol_simple") <= thresholds.ml_vol)),
        "B_ML_Return_Filter_Optuna_Loose": combined.filter((pl.col("skew_z") >= thresholds.ml_skew) & (pl.col("p_good_optuna") >= thresholds.ml_good)),
        "C_ML_Return_Filter_Plus_Vol_Filter_Optuna_Loose": combined.filter((pl.col("skew_z") >= thresholds.ml_skew) & (pl.col("p_good_optuna") >= thresholds.ml_good) & (pl.col("p_vol_optuna") <= thresholds.ml_vol)),
        "D_Dynamic_Size_By_Simple_Vol_Model_Loose": dynamic_simple,
    }


def add_dynamic_vol_sized_returns(trades: pl.DataFrame) -> pl.DataFrame:
    required_cols = [
        "p_vol_simple",
        "short_put_price",
        "long_call_price",
        "protective_put_price",
        "exit_short_put_price",
        "exit_long_call_price",
        "exit_protective_put_price",
        "short_put_K",
        "long_call_K",
        "protective_put_K",
    ]
    missing = [col for col in required_cols if col not in trades.columns]
    if trades.is_empty() or missing:
        if missing:
            print(f"Dynamic vol sizing skipped; missing columns: {missing}")
        return trades.head(0)

    # p_vol_simple is a risk signal, not an Optuna signal. Higher p_vol shifts
    # the seagull toward less short-put exposure and more downside protection.
    sized = (
        trades.with_columns((((pl.col("p_vol_simple") - 0.40) / 0.40).clip(0.0, 1.0)).alias("vol_risk_score"))
        .with_columns(
            (1.00 - 0.40 * pl.col("vol_risk_score")).alias("q_short_put"),
            (1.00 - 0.20 * pl.col("vol_risk_score")).alias("q_long_call"),
            (1.00 + 0.50 * pl.col("vol_risk_score")).alias("q_protective_put"),
        )
        .with_columns(
            (
                pl.col("q_short_put") * pl.col("short_put_price")
                - pl.col("q_long_call") * pl.col("long_call_price")
                - pl.col("q_protective_put") * pl.col("protective_put_price")
            ).alias("dynamic_net_premium"),
            (
                pl.col("q_short_put") * pl.col("exit_short_put_price")
                - pl.col("q_long_call") * pl.col("exit_long_call_price")
                - pl.col("q_protective_put") * pl.col("exit_protective_put_price")
            ).alias("dynamic_exit_cost"),
        )
        .with_columns((pl.col("dynamic_net_premium") - pl.col("dynamic_exit_cost")).alias("dynamic_trade_pnl"))
    )
    expiry_points = [
        pl.lit(0.0).alias("_S_expiry"),
        pl.col("protective_put_K").alias("_S_expiry"),
        pl.col("short_put_K").alias("_S_expiry"),
        pl.col("long_call_K").alias("_S_expiry"),
    ]
    pnl_at_points = []
    for idx, s_expr in enumerate(expiry_points):
        short_put_payoff = pl.when((pl.col("short_put_K") - s_expr) > 0.0).then(pl.col("short_put_K") - s_expr).otherwise(0.0)
        long_call_payoff = pl.when((s_expr - pl.col("long_call_K")) > 0.0).then(s_expr - pl.col("long_call_K")).otherwise(0.0)
        protective_put_payoff = pl.when((pl.col("protective_put_K") - s_expr) > 0.0).then(pl.col("protective_put_K") - s_expr).otherwise(0.0)
        pnl_at_points.append(
            (
                pl.col("dynamic_net_premium")
                - pl.col("q_short_put") * short_put_payoff
                + pl.col("q_long_call") * long_call_payoff
                + pl.col("q_protective_put") * protective_put_payoff
            ).alias(f"_dynamic_expiry_pnl_{idx}")
        )
    raw_dynamic_loss = -pl.min_horizontal([f"_dynamic_expiry_pnl_{idx}" for idx in range(len(pnl_at_points))])
    sized = sized.with_columns(pnl_at_points).with_columns(
        pl.when(raw_dynamic_loss > 1e-9).then(raw_dynamic_loss).otherwise(1e-9).alias("dynamic_max_loss")
    )
    return (
        sized.with_columns((pl.col("dynamic_trade_pnl") / pl.col("dynamic_max_loss")).alias("dynamic_trade_return_on_risk"))
        .with_columns(
            pl.col("dynamic_trade_pnl").alias("trade_pnl"),
            pl.col("dynamic_trade_return_on_risk").alias("trade_return_on_risk"),
        )
        .drop([f"_dynamic_expiry_pnl_{idx}" for idx in range(len(pnl_at_points))])
    )


def plot_strategy_equity_curves(strategy_trades: Dict[str, pl.DataFrame], output_png: Path, risk_per_trade: float, initial_capital: float = 1_000_000.0) -> None:
    if plt is None:
        print("matplotlib is not available; skipped equity curve plot.")
        return

    colors = {
        "A_Baseline_Seagull_Strict": "#2f4b7c",
        "B_ML_Return_Filter_Simple_Loose": "#00a6a6",
        "C_ML_Return_Filter_Plus_Vol_Filter_Simple_Loose": "#59a14f",
        "B_ML_Return_Filter_Optuna_Loose": "#f28e2b",
        "C_ML_Return_Filter_Plus_Vol_Filter_Optuna_Loose": "#e15759",
        "D_Dynamic_Size_By_Simple_Vol_Model_Loose": "#7b4ab2",
    }
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    fig.suptitle("TXO Seagull OOS Equity Curves: Simple Average N-En vs Optuna-Weighted N-En", fontsize=13)

    for strategy_name, trades in strategy_trades.items():
        curve = build_capital_curve(trades, risk_per_trade, initial_capital)
        if curve.is_empty():
            continue
        curve = curve.sort("Date")
        dates = curve["Date"].to_list()
        equity = curve["equity"].to_list()
        drawdown = (curve["drawdown_pct"] * 100.0).to_list()
        label = strategy_name.replace("_Strict", "").replace("_Loose", "").replace("_", " ")
        axes[0].plot(dates, equity, label=label, linewidth=1.8, color=colors.get(strategy_name))
        axes[1].plot(dates, drawdown, label=label, linewidth=1.4, color=colors.get(strategy_name))

    axes[0].set_ylabel("Equity")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(loc="upper left", fontsize=8)
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].set_xlabel("Date")
    axes[1].grid(True, alpha=0.25)
    fig.text(0.01, 0.01, f"Initial capital={initial_capital:,.0f}; risk per trade={risk_per_trade:.2%}; fixed 5-trading-day exit.", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(output_png, dpi=160)
    plt.close(fig)
    print(f"Wrote equity curve plot: {output_png.resolve()}")


def strategy_parameter_rows(thresholds: StrategyThresholds) -> List[Dict[str, float | str]]:
    return [
        {
            "strategy_version": "A_Baseline_Seagull_Strict",
            "ensemble_method": "none_rule_based",
            "skew_threshold": thresholds.baseline_skew,
            "p_good_threshold": np.nan,
            "p_vol_threshold": np.nan,
            "uses_optuna_weights": False,
            "note": "Stricter rule-based benchmark.",
        },
        {
            "strategy_version": "B_ML_Return_Filter_Simple_Loose",
            "ensemble_method": "simple_average_nen",
            "skew_threshold": thresholds.ml_skew,
            "p_good_threshold": thresholds.ml_good,
            "p_vol_threshold": np.nan,
            "uses_optuna_weights": False,
            "note": "Looser return ML filter.",
        },
        {
            "strategy_version": "C_ML_Return_Filter_Plus_Vol_Filter_Simple_Loose",
            "ensemble_method": "simple_average_nen",
            "skew_threshold": thresholds.ml_skew,
            "p_good_threshold": thresholds.ml_good,
            "p_vol_threshold": thresholds.ml_vol,
            "uses_optuna_weights": False,
            "note": "Looser return ML filter plus looser volatility filter.",
        },
        {
            "strategy_version": "B_ML_Return_Filter_Optuna_Loose",
            "ensemble_method": "optuna_weighted_nen",
            "skew_threshold": thresholds.ml_skew,
            "p_good_threshold": thresholds.ml_good,
            "p_vol_threshold": np.nan,
            "uses_optuna_weights": True,
            "note": "Optuna still optimizes ensemble weights only, not model hyperparameters.",
        },
        {
            "strategy_version": "C_ML_Return_Filter_Plus_Vol_Filter_Optuna_Loose",
            "ensemble_method": "optuna_weighted_nen",
            "skew_threshold": thresholds.ml_skew,
            "p_good_threshold": thresholds.ml_good,
            "p_vol_threshold": thresholds.ml_vol,
            "uses_optuna_weights": True,
            "note": "Optuna weighted probabilities with looser strategy thresholds.",
        },
        {
            "strategy_version": "D_Dynamic_Size_By_Simple_Vol_Model_Loose",
            "ensemble_method": "simple_average_nen_dynamic_sizing",
            "skew_threshold": thresholds.ml_skew,
            "p_good_threshold": thresholds.ml_good,
            "p_vol_threshold": np.nan,
            "uses_optuna_weights": False,
            "note": "Uses p_vol_simple for leg sizing; requires non-null p_vol_simple.",
        },
    ]


def run_seagull_backtests(
    combined: pl.DataFrame,
    output_csv: Path,
    output_summary: Path,
    risk_per_trade: float = 0.03,
    initial_capital: float = 1_000_000.0,
    thresholds: StrategyThresholds = StrategyThresholds(),
) -> pl.DataFrame:
    strategy_trades = make_strategy_trade_sets(combined, thresholds)
    pl.DataFrame(strategy_parameter_rows(thresholds)).write_csv(output_csv.with_name("txo_strategy_parameter_versions.csv"))
    dynamic_trades = strategy_trades.get("D_Dynamic_Size_By_Simple_Vol_Model_Loose", pl.DataFrame())
    if not dynamic_trades.is_empty():
        dynamic_cols = [
            "trade_id",
            "Date",
            "expiration_date",
            "short_put_K",
            "long_call_K",
            "protective_put_K",
            "p_good_simple",
            "p_vol_simple",
            "vol_risk_score",
            "q_short_put",
            "q_long_call",
            "q_protective_put",
            "dynamic_net_premium",
            "dynamic_exit_cost",
            "dynamic_trade_pnl",
            "dynamic_max_loss",
            "dynamic_trade_return_on_risk",
        ]
        dynamic_trades.select([col for col in dynamic_cols if col in dynamic_trades.columns]).write_csv(
            output_csv.with_name("txo_dynamic_vol_sizing_trades.csv")
        )
    rows = [
        summarize_strategy(trades, strategy_name, risk_per_trade, initial_capital)
        for strategy_name, trades in strategy_trades.items()
    ]
    results = pl.DataFrame(rows)
    results.write_csv(output_csv)
    lines = [
        "TXO Moderate-OTM Risk-Defined Bullish Seagull Backtest Summary",
        "",
        f"Capital assumption: initial_capital={initial_capital:,.0f}; risk_per_trade={risk_per_trade:.2%}",
        "Each trade risks risk_per_trade * start-of-day equity; equity compounds after each trading day.",
        f"Thresholds: baseline_skew={thresholds.baseline_skew:.2f}; ml_skew={thresholds.ml_skew:.2f}; "
        f"ml_good={thresholds.ml_good:.2f}; ml_vol={thresholds.ml_vol:.2f}",
        "",
        "Final strategy comparison:",
        "strategy_version, Sharpe, MaxDD, WinRate, Trades, EndingEquity, AverageReturn, MedianReturn",
    ]
    for row in rows:
        lines.append(
            f"{row['strategy_version']}: Sharpe={row['sharpe_ratio']:.4f}, "
            f"MaxDD={row['max_drawdown']:.4%}, WinRate={row['win_rate']:.4f}, "
            f"Trades={row['trade_count']}, EndingEquity={row['ending_equity']:,.0f}, "
            f"AverageReturn={row['AverageReturn']:.6f}, MedianReturn={row['MedianReturn']:.6f}"
        )
    output_summary.write_text("\n".join(lines), encoding="utf-8")
    plot_strategy_equity_curves(
        strategy_trades,
        output_summary.with_name("txo_seagull_equity_curves_simple_vs_optuna.png"),
        risk_per_trade,
        initial_capital,
    )
    for row in rows:
        print(
            f"{row['strategy_version']}: Sharpe={row['sharpe_ratio']:.4f}, "
            f"max_drawdown={row['max_drawdown']:.4%}, win_rate={row['win_rate']:.4f}, "
            f"trade_count={row['trade_count']}, ending_equity={row['ending_equity']:,.0f}"
        )
    return results


def print_top_missing_coverage(df: pl.DataFrame, cols: List[str], n: int = 10) -> None:
    rows = []
    for col in cols:
        if col in df.columns:
            coverage = float(df.select(pl.col(col).is_not_null().mean()).item())
            rows.append({"column": col, "coverage": coverage, "missing": 1.0 - coverage})
    top = sorted(rows, key=lambda row: row["missing"], reverse=True)[:n]
    print("feature coverage top missing columns:")
    for row in top:
        print(f"  {row['column']}: coverage={row['coverage']:.4f}, missing={row['missing']:.4f}")


def run_seagull_pipeline(
    features: pl.DataFrame,
    output_dir: Path,
    top_k: int,
    device: str,
    risk_per_trade: float,
    initial_capital: float,
    optuna_trials: int,
    thresholds: StrategyThresholds,
    hyperparameter_best_path: Optional[Path] = None,
) -> None:
    clean_previous_seagull_outputs(output_dir)
    hyperparameter_overrides = load_hyperparameter_overrides(hyperparameter_best_path)
    features = add_market_regime_features(features)
    candidates = build_seagull_candidates(features)
    candidates.write_parquet(output_dir / "txo_seagull_candidates.parquet")
    print(f"seagull candidate count: {candidates.height}")

    with_return_target, return_stats = add_seagull_return_target(candidates, features, horizon_days=5)
    full = add_future_vol_targets(with_return_target, features)
    full.write_parquet(output_dir / "txo_seagull_features_with_targets.parquet")
    write_seagull_feature_coverage(full, output_dir)
    print(
        "target coverage: "
        f"return={return_stats['return_target_coverage']:.4f} "
        f"({int(return_stats['return_target_valid'])}/{int(return_stats['return_target_total_candidates'])}), "
        f"vol20={float(full.select(pl.col('y_future_vol_above_iv').is_not_null().mean()).item()):.4f}"
    )
    print_top_missing_coverage(full, sorted(set(SEAGULL_RETURN_FEATURES + SEAGULL_VOL_FEATURES)))

    return_model_df = full.drop_nulls(["y_good_trade"])
    vol_model_df = full.drop_nulls(["y_future_vol_above_iv"])
    write_ml_training_dataset_audit(return_model_df, vol_model_df, output_dir)
    return_pred, return_weight_log = run_walk_forward_classifier(
        return_model_df,
        "y_good_trade",
        SEAGULL_RETURN_FEATURES,
        "p_good",
        output_dir / "txo_return_model_oos_predictions.csv",
        output_dir / "txo_return_model_oos_metrics.csv",
        top_k,
        device,
        optuna_trials,
        hyperparameter_overrides=hyperparameter_overrides,
    )
    vol_pred, vol_weight_log = run_walk_forward_classifier(
        vol_model_df,
        "y_future_vol_above_iv",
        SEAGULL_VOL_FEATURES,
        "p_vol",
        output_dir / "txo_vol_model_oos_predictions.csv",
        output_dir / "txo_vol_model_oos_metrics.csv",
        top_k,
        device,
        optuna_trials,
        hyperparameter_overrides=hyperparameter_overrides,
    )
    non_empty_weight_logs = [frame for frame in [return_weight_log, vol_weight_log] if not frame.is_empty()]
    weight_logs = pl.concat(non_empty_weight_logs, how="vertical") if non_empty_weight_logs else pl.DataFrame(
        {
            "window_id": [],
            "train_start": [],
            "train_end": [],
            "valid_start": [],
            "valid_end": [],
            "test_start": [],
            "test_end": [],
            "model_type": [],
            "objective": [],
            "w_rf": [],
            "w_gbr": [],
            "w_dart": [],
            "w_ffn": [],
            "valid_score": [],
            "valid_selected_trades": [],
            "n_trials": [],
            "used_optuna": [],
        }
    )
    weight_logs.write_csv(output_dir / "optuna_weight_log.csv")
    combined = combine_oos_predictions(
        return_pred,
        vol_pred,
        output_dir / "txo_seagull_combined_oos_predictions.csv",
        output_dir / "oos_predictions_with_simple_and_optuna.csv",
    )
    run_seagull_backtests(
        combined,
        output_dir / "txo_seagull_backtest_results.csv",
        output_dir / "txo_seagull_backtest_summary.txt",
        risk_per_trade,
        initial_capital,
        thresholds,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Polars TXO option-only predictors and simplified N-En.")
    parser.add_argument("--input", default="txo_options (2).csv")
    parser.add_argument("--output-dir", default="txo_seagull_mvp_outputs")
    parser.add_argument("--target-col", default=None)
    parser.add_argument("--task", choices=["regression", "classification"], default="regression")
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--export-features-only", action="store_true")
    parser.add_argument("--run-seagull", action="store_true", help="Build seagull targets, run walk-forward N-En, and backtest strategy filters.")
    parser.add_argument("--initial-capital", type=float, default=1_000_000.0)
    parser.add_argument("--risk-per-trade", type=float, default=0.03, help="Fraction of start-of-day equity risked per trade.")
    parser.add_argument("--optuna-trials", type=int, default=100, help="Validation-only ensemble weight optimization trials per walk-forward window.")
    parser.add_argument("--baseline-skew-threshold", type=float, default=1.25, help="Stricter rule-based baseline skew_z entry threshold.")
    parser.add_argument("--ml-skew-threshold", type=float, default=1.0, help="ML strategy skew_z entry threshold.")
    parser.add_argument("--ml-good-threshold", type=float, default=0.55, help="Looser p_good threshold for ML return filters.")
    parser.add_argument("--ml-vol-threshold", type=float, default=0.70, help="Looser p_vol threshold for ML volatility filters.")
    parser.add_argument("--run-hyperparameter-search", action="store_true", help="Run Optuna hyperparameter search on the saved seagull feature/target parquet.")
    parser.add_argument("--hparam-trials", type=int, default=10, help="Optuna hyperparameter search trials per model/window.")
    parser.add_argument("--hparam-model-types", choices=["return", "volatility", "both"], default="both", help="Which ML task to tune with Optuna hyperparameter search.")
    parser.add_argument("--hparam-test-years", default="2023", help="Comma-separated test years to tune, or 'all'. Default keeps the search fast.")
    parser.add_argument(
        "--hyperparameter-best-path",
        default=None,
        help="Optional txo_optuna_hyperparameter_search_best.csv to reuse Optuna-tuned model hyperparameters in the main seagull walk-forward backtest.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_device = resolve_device(args.device)
    print(f"ML device: {resolved_device}")
    if torch is not None:
        print(f"PyTorch CUDA available: {torch.cuda.is_available()}")

    if args.run_hyperparameter_search:
        full_path = output_dir / "txo_seagull_features_with_targets.parquet"
        if not full_path.exists():
            raise FileNotFoundError(f"Missing {full_path}. Run --run-seagull once before hyperparameter search.")
        full = pl.read_parquet(full_path)
        run_hyperparameter_search_report(
            full,
            output_dir,
            args.device,
            args.hparam_trials,
            args.hparam_model_types,
            args.hparam_test_years,
        )
        return

    option_rows = read_and_expand_option_rows(Path(args.input))
    features = add_option_only_predictors(option_rows)
    feature_path = output_dir / "txo_option_only_features.csv"
    features.write_csv(feature_path)
    write_coverage(features, output_dir)
    print(f"Wrote features: {feature_path.resolve()}")

    if args.export_features_only:
        print("Feature export only; no model was fitted.")
        return
    if args.run_seagull or args.target_col is None:
        thresholds = StrategyThresholds(
            baseline_skew=args.baseline_skew_threshold,
            ml_skew=args.ml_skew_threshold,
            ml_good=args.ml_good_threshold,
            ml_vol=args.ml_vol_threshold,
        )
        run_seagull_pipeline(
            features,
            output_dir,
            args.top_k,
            args.device,
            args.risk_per_trade,
            args.initial_capital,
            args.optuna_trials,
            thresholds,
            Path(args.hyperparameter_best_path) if args.hyperparameter_best_path else None,
        )
        return
    if args.target_col is None or args.target_col not in features.columns:
        raise ValueError("Provide --target-col after adding a target label to the feature file.")
    run_walk_forward(features, args.target_col, args.task, output_dir, args.top_k, args.device)


if __name__ == "__main__":
    main()
