"""
Option-only predictor builder and simplified nonlinear ensemble for TXO options.

Input columns:
    Date, expiration/expiration_date, S0, r, DTE, K,
    c_last, c_volume, p_last, p_volume, call_iv, put_iv

The raw TXO file stores strike-level values as list strings. This script expands
the chains into option-level rows, builds option-only predictors, and provides a
GPU-aware simplified N-En model:

    N-En simplified = average(RF, GBR, Dart/XGBoost, FFN)

The target is intentionally supplied by the user later. Until a target column is
available, use --export-features-only to create the feature dataset.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
from math import erf, exp, log, pi, sqrt
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, mean_squared_error, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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


LIST_COLUMNS = ["K", "c_last", "c_volume", "p_last", "p_volume", "call_iv", "put_iv"]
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


@dataclass(frozen=True)
class SplitSpec:
    split_id: int
    train_start_year: int
    train_end_year: int
    val_start_year: int
    val_end_year: int
    test_year: int


def parse_list(value) -> List[float]:
    if isinstance(value, list):
        parsed = value
    else:
        try:
            parsed = ast.literal_eval(str(value).replace("nan", "None"))
        except Exception:
            return []
    if not isinstance(parsed, list):
        return []
    return [np.nan if x is None else float(x) for x in parsed]


def norm_pdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / sqrt(2.0 * pi)


def norm_cdf_array(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(erf)(x / sqrt(2.0)))


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch is not None and torch.cuda.is_available() else "cpu"
    return device


def read_and_expand_option_rows(input_path: Path) -> pd.DataFrame:
    raw = pd.read_csv(input_path)
    if "expiration" in raw.columns and "expiration_date" not in raw.columns:
        raw = raw.rename(columns={"expiration": "expiration_date"})

    raw["Date"] = pd.to_datetime(raw["Date"])
    raw["expiration_date"] = pd.to_datetime(raw["expiration_date"])

    parsed_cols = {col: raw[col].map(parse_list) for col in LIST_COLUMNS}
    lengths = pd.DataFrame({col: parsed_cols[col].map(len) for col in LIST_COLUMNS})
    valid_mask = lengths.eq(lengths["K"], axis=0).all(axis=1)
    skipped = int((~valid_mask).sum())
    if skipped:
        print(f"Skipped rows with mismatched list lengths: {skipped}")

    base = raw.loc[valid_mask, ["Date", "expiration_date", "S0", "r", "DTE"]].reset_index(drop=True)
    for col in LIST_COLUMNS:
        base[col] = parsed_cols[col].loc[valid_mask].reset_index(drop=True)

    expanded = base.explode(LIST_COLUMNS, ignore_index=True)
    for col in ["S0", "r", "DTE"] + LIST_COLUMNS:
        expanded[col] = pd.to_numeric(expanded[col], errors="coerce")

    # TXO IVs are stored as percentages in the current file, e.g. 31.73.
    for col in ["call_iv", "put_iv"]:
        finite = expanded[col].dropna()
        if not finite.empty and finite.median() > 2.0:
            expanded[col] = expanded[col] / 100.0

    return expanded


def add_option_only_predictors(option_df: pd.DataFrame) -> pd.DataFrame:
    df = option_df.copy()
    df["tau"] = df["DTE"] / 365.0
    df["moneyness"] = df["K"] / df["S0"]
    df["log_moneyness"] = np.log(df["moneyness"])
    df["iv_mid"] = df[["call_iv", "put_iv"]].mean(axis=1, skipna=True)

    group_cols = ["Date", "expiration_date"]
    atm_rows = (
        df.loc[df["iv_mid"].notna()]
        .assign(_abs_log_moneyness=lambda x: x["log_moneyness"].abs())
        .sort_values(group_cols + ["_abs_log_moneyness"])
        .drop_duplicates(group_cols, keep="first")
        [group_cols + ["iv_mid"]]
        .rename(columns={"iv_mid": "ATM_IV"})
    )
    df = df.merge(atm_rows, on=group_cols, how="left")

    atm_components = (
        df.assign(_abs_log_moneyness=lambda x: x["log_moneyness"].abs())
        .sort_values(group_cols + ["_abs_log_moneyness"])
        .groupby(group_cols, as_index=False)
        .agg(
            atm_call_price=("c_last", "first"),
            atm_put_price=("p_last", "first"),
            atm_call_iv_for_diff=("call_iv", "first"),
            atm_put_iv_for_diff=("put_iv", "first"),
        )
    )
    nearest_call = (
        df.loc[df["c_last"].notna()]
        .assign(_abs_log_moneyness=lambda x: x["log_moneyness"].abs())
        .sort_values(group_cols + ["_abs_log_moneyness"])
        .drop_duplicates(group_cols, keep="first")
        [group_cols + ["c_last", "call_iv"]]
        .rename(columns={"c_last": "nearest_atm_call_price", "call_iv": "nearest_atm_call_iv"})
    )
    nearest_put = (
        df.loc[df["p_last"].notna()]
        .assign(_abs_log_moneyness=lambda x: x["log_moneyness"].abs())
        .sort_values(group_cols + ["_abs_log_moneyness"])
        .drop_duplicates(group_cols, keep="first")
        [group_cols + ["p_last", "put_iv"]]
        .rename(columns={"p_last": "nearest_atm_put_price", "put_iv": "nearest_atm_put_iv"})
    )
    df = df.merge(atm_components, on=group_cols, how="left")
    df = df.merge(nearest_call, on=group_cols, how="left")
    df = df.merge(nearest_put, on=group_cols, how="left")

    denom = df["ATM_IV"] * np.sqrt(df["tau"])
    df["standardized_moneyness"] = df["log_moneyness"] / denom.replace(0, np.nan)
    row_put_minus_call = df["put_iv"] - df["call_iv"]
    atm_put_minus_call = df["nearest_atm_put_iv"] - df["nearest_atm_call_iv"]
    df["put_iv_minus_call_iv"] = row_put_minus_call.fillna(atm_put_minus_call)
    df["IV_skew"] = df["put_iv"] - df["ATM_IV"]

    df["total_volume"] = df["c_volume"] + df["p_volume"]
    df["put_call_volume_ratio"] = df["p_volume"] / df["c_volume"].replace(0, np.nan)
    df["volume_imbalance"] = (df["p_volume"] - df["c_volume"]) / df["total_volume"].replace(0, np.nan)

    row_straddle = df["c_last"] + df["p_last"]
    atm_straddle = df["nearest_atm_call_price"] + df["nearest_atm_put_price"]
    df["straddle_price"] = row_straddle.fillna(atm_straddle)
    df["straddle_yield"] = df["straddle_price"] / df["S0"]

    daily_s0 = df.groupby("Date")["S0"].first().sort_index()
    daily_rv = daily_s0.pct_change().rolling(20).std() * np.sqrt(252)
    daily_rv = daily_rv.rename("realized_vol_20d")
    df = df.merge(daily_rv, left_on="Date", right_index=True, how="left")
    df["IV_RV_spread"] = df["ATM_IV"] - df["realized_vol_20d"]

    sigma = df["iv_mid"].fillna(df["ATM_IV"])
    valid = (
        (df["S0"] > 0)
        & (df["K"] > 0)
        & (df["tau"] > 0)
        & (sigma > 0)
        & sigma.notna()
    )
    sqrt_tau = np.sqrt(df["tau"].where(valid))
    d1 = (np.log(df["S0"] / df["K"]) + (df["r"] + 0.5 * sigma * sigma) * df["tau"]) / (sigma * sqrt_tau)

    df["bs_delta"] = np.nan
    df["bs_call_delta"] = np.nan
    df["bs_put_delta"] = np.nan
    df["bs_gamma"] = np.nan
    df["bs_theta"] = np.nan
    df["bs_call_theta"] = np.nan
    df["bs_put_theta"] = np.nan
    df["bs_vega"] = np.nan

    pdf_d1 = norm_pdf(d1)
    cdf_d1 = norm_cdf_array(d1)
    d2 = d1 - sigma * sqrt_tau
    cdf_d2 = norm_cdf_array(d2)
    cdf_minus_d1 = norm_cdf_array(-d1)
    cdf_minus_d2 = norm_cdf_array(-d2)

    df.loc[valid, "bs_delta"] = cdf_d1[valid]
    df.loc[valid, "bs_call_delta"] = cdf_d1[valid]
    df.loc[valid, "bs_put_delta"] = (cdf_d1 - 1.0)[valid]
    df.loc[valid, "bs_gamma"] = (pdf_d1 / (df["S0"] * sigma * sqrt_tau))[valid]
    df.loc[valid, "bs_vega"] = (df["S0"] * pdf_d1 * sqrt_tau / 100.0)[valid]
    call_theta_annual = -df["S0"] * pdf_d1 * sigma / (2 * sqrt_tau) - df["r"] * df["K"] * np.exp(-df["r"] * df["tau"]) * cdf_d2
    put_theta_annual = -df["S0"] * pdf_d1 * sigma / (2 * sqrt_tau) + df["r"] * df["K"] * np.exp(-df["r"] * df["tau"]) * cdf_minus_d2
    df.loc[valid, "bs_theta"] = (call_theta_annual / 365.0)[valid]
    df.loc[valid, "bs_call_theta"] = (call_theta_annual / 365.0)[valid]
    df.loc[valid, "bs_put_theta"] = (put_theta_annual / 365.0)[valid]

    return df


class TorchFFNRegressor(BaseEstimator, RegressorMixin):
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
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(torch.from_numpy(X_np), torch.from_numpy(y_np)),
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
        X_np = np.asarray(X, dtype=np.float32)
        self.model_.eval()
        with torch.no_grad():
            pred = self.model_(torch.from_numpy(X_np).to(self.device_)).detach().cpu().numpy()
        return pred.reshape(-1)


class TorchFFNClassifier(TorchFFNRegressor, ClassifierMixin):
    def fit(self, X, y):
        if torch is None:
            raise ImportError("PyTorch is required for FFN.")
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
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(torch.from_numpy(X_np), torch.from_numpy(y_np)),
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
        X_np = np.asarray(X, dtype=np.float32)
        self.model_.eval()
        with torch.no_grad():
            logits = self.model_(torch.from_numpy(X_np).to(self.device_))
            prob1 = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
        return np.column_stack([1.0 - prob1, prob1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def model_grid(model_name: str) -> List[Dict]:
    if model_name == "RF":
        return [
            {"n_estimators": 200, "max_depth": depth, "subsample": 0.8, "colsample_bynode": 0.8}
            for depth in [3, 5, 8]
        ]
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
        booster = "dart" if model_name == "Dart" else "gbtree"
        model = model_cls(
            booster=booster,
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

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )


def predict_score(model, task: str, X: pd.DataFrame) -> np.ndarray:
    if task == "classification" and hasattr(model.named_steps["model"], "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return np.asarray(model.predict(X), dtype=float)


def validation_loss(task: str, y: pd.Series, pred: np.ndarray) -> float:
    if task == "classification":
        label = (pred >= 0.5).astype(int)
        return -roc_auc_score(y, pred) if len(np.unique(y)) == 2 else -accuracy_score(y, label)
    return mean_squared_error(y, pred)


def fit_nen_simplified(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    task: str,
    top_k: int,
    device: str,
    random_state: int,
) -> Tuple[np.ndarray, Dict[str, List[Dict]]]:
    selected: Dict[str, List[Dict]] = {}
    test_class_predictions = []
    X_train_val = pd.concat([X_train, X_val], axis=0)
    y_train_val = pd.concat([y_train, y_val], axis=0)

    for model_name in ["RF", "GBR", "Dart", "FFN"]:
        candidates = []
        for params in model_grid(model_name):
            model = build_model(model_name, task, params, device, random_state)
            model.fit(X_train, y_train)
            pred_val = predict_score(model, task, X_val)
            candidates.append((validation_loss(task, y_val, pred_val), params))
        candidates.sort(key=lambda x: x[0])
        selected[model_name] = [params for _, params in candidates[:top_k]]

        preds = []
        for params in selected[model_name]:
            model = build_model(model_name, task, params, device, random_state)
            model.fit(X_train_val, y_train_val)
            preds.append(predict_score(model, task, X_test))
        test_class_predictions.append(np.mean(np.column_stack(preds), axis=1))

    return np.mean(np.column_stack(test_class_predictions), axis=1), selected


def make_splits(df: pd.DataFrame, test_start_year: int, test_end_year: Optional[int]) -> List[SplitSpec]:
    max_year = int(df["Date"].dt.year.max()) if test_end_year is None else test_end_year
    specs = []
    for test_year in range(test_start_year, max_year + 1):
        val_end = test_year - 1
        val_start = val_end - 1
        train_end = val_start - 1
        if train_end < 2006:
            continue
        specs.append(SplitSpec(test_year, 2002, train_end, val_start, val_end, test_year))
    return specs


def run_walk_forward(df: pd.DataFrame, target_col: str, task: str, output_dir: Path, top_k: int, device: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    specs = make_splits(df, test_start_year=2009, test_end_year=None)
    pd.DataFrame([s.__dict__ for s in specs]).to_csv(output_dir / "splits_config.csv", index=False)

    metric_rows = []
    pred_frames = []
    features = FEATURE_COLUMNS
    for spec in specs:
        train = df[(df["Date"].dt.year >= spec.train_start_year) & (df["Date"].dt.year <= spec.train_end_year)]
        val = df[(df["Date"].dt.year >= spec.val_start_year) & (df["Date"].dt.year <= spec.val_end_year)]
        test = df[df["Date"].dt.year == spec.test_year]
        train = train.dropna(subset=[target_col])
        val = val.dropna(subset=[target_col])
        test = test.dropna(subset=[target_col])
        if train.empty or val.empty or test.empty:
            continue

        pred = fit_nen_simplified(
            train[features], train[target_col],
            val[features], val[target_col],
            test[features],
            task=task,
            top_k=top_k,
            device=device,
            random_state=42,
        )[0]

        if task == "classification":
            metric = {"accuracy": accuracy_score(test[target_col], (pred >= 0.5).astype(int))}
            if len(np.unique(test[target_col])) == 2:
                metric["roc_auc"] = roc_auc_score(test[target_col], pred)
        else:
            metric = {"rmse": mean_squared_error(test[target_col], pred, squared=False)}
        metric_rows.append({"test_year": spec.test_year, "test_rows": len(test), **metric})

        pred_frame = test[["Date", "expiration_date", "K", target_col]].copy()
        pred_frame["test_year"] = spec.test_year
        pred_frame["nen_pred"] = pred
        pred_frames.append(pred_frame)

    pd.DataFrame(metric_rows).to_csv(output_dir / "oos_metrics_by_year.csv", index=False)
    if pred_frames:
        pd.concat(pred_frames, ignore_index=True).to_csv(output_dir / "test_predictions.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="TXO option-only predictor and simplified N-En pipeline.")
    parser.add_argument("--input", default="txo_options (2).csv")
    parser.add_argument("--output-dir", default="txo_option_only_nen_outputs")
    parser.add_argument("--target-col", default=None)
    parser.add_argument("--task", choices=["regression", "classification"], default="regression")
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--export-features-only", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    option_rows = read_and_expand_option_rows(Path(args.input))
    features = add_option_only_predictors(option_rows)
    feature_path = output_dir / "txo_option_only_features.csv"
    features.to_csv(feature_path, index=False)
    print(f"Wrote features: {feature_path.resolve()}")

    coverage = pd.DataFrame(
        {
            "predictor": FEATURE_COLUMNS,
            "non_null": [int(features[col].notna().sum()) for col in FEATURE_COLUMNS],
            "coverage": [float(features[col].notna().mean()) for col in FEATURE_COLUMNS],
        }
    )
    coverage.to_csv(output_dir / "predictor_coverage.csv", index=False)

    if args.export_features_only:
        print("Feature export only; no model was fitted.")
        return
    if args.target_col is None or args.target_col not in features.columns:
        raise ValueError("Provide --target-col after adding a target label to the feature file.")

    run_walk_forward(features, args.target_col, args.task, output_dir, args.top_k, args.device)


if __name__ == "__main__":
    main()
