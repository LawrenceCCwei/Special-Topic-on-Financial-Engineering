"""
SABR surface features and feature-importance analysis for the TXO seagull ML dataset.

This script does not replace the main seagull pipeline. It reads the existing
option-level feature file and seagull trade-level target file, calibrates SABR
only for Date-expiration surfaces used by seagull candidates, appends SABR
features, and runs walk-forward permutation importance for the return model.

Data preparation uses Polars. The only NumPy boundary is SABR calibration and
model fitting/permutation importance.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import polars as pl
from scipy.optimize import least_squares
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover
    XGBClassifier = None


BASE_RETURN_FEATURES = [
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

SABR_FEATURES = [
    "sabr_alpha",
    "sabr_rho",
    "sabr_nu",
    "sabr_atm_iv",
    "sabr_iv_slope_95_105",
    "sabr_curvature_95_105",
    "sabr_rmse",
    "sabr_n_strikes",
    "short_put_sabr_iv",
    "long_call_sabr_iv",
    "protective_put_sabr_iv",
    "short_put_sabr_residual",
    "long_call_sabr_residual",
    "protective_put_sabr_residual",
    "sabr_put_call_residual_gap",
    "sabr_protective_residual_gap",
    "sabr_put_skew",
    "sabr_put_call_gap",
]


@dataclass(frozen=True)
class SplitSpec:
    split_id: int
    train_start_year: int
    train_end_year: int
    val_start_year: int
    val_end_year: int
    test_year: int


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def hagan_sabr_lognormal_vol(
    f: np.ndarray | float,
    k: np.ndarray | float,
    tau: float,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
) -> np.ndarray:
    f_arr = np.asarray(f, dtype=float)
    k_arr = np.asarray(k, dtype=float)
    f_arr = np.maximum(f_arr, 1e-12)
    k_arr = np.maximum(k_arr, 1e-12)
    tau = max(float(tau), 1e-8)
    alpha = max(float(alpha), 1e-8)
    beta = float(beta)
    rho = float(np.clip(rho, -0.999, 0.999))
    nu = max(float(nu), 1e-8)

    fk_beta = (f_arr * k_arr) ** ((1.0 - beta) / 2.0)
    log_fk = np.log(f_arr / k_arr)
    one_minus_beta = 1.0 - beta
    denom = fk_beta * (
        1.0
        + (one_minus_beta**2 / 24.0) * log_fk**2
        + (one_minus_beta**4 / 1920.0) * log_fk**4
    )
    z = (nu / alpha) * fk_beta * log_fk
    sqrt_term = np.sqrt(np.maximum(1.0 - 2.0 * rho * z + z**2, 1e-14))
    x_z = np.log(np.maximum((sqrt_term + z - rho) / (1.0 - rho), 1e-14))
    z_over_x = np.where(np.abs(z) < 1e-7, 1.0 - 0.5 * rho * z, z / x_z)
    time_adj = 1.0 + (
        (one_minus_beta**2 / 24.0) * (alpha**2 / ((f_arr * k_arr) ** one_minus_beta))
        + 0.25 * rho * beta * nu * alpha / fk_beta
        + ((2.0 - 3.0 * rho**2) / 24.0) * nu**2
    ) * tau
    return np.maximum((alpha / denom) * z_over_x * time_adj, 1e-8)


def calibrate_sabr_surface(surface: pl.DataFrame, beta: float, min_strikes: int) -> Optional[Dict]:
    clean = (
        surface.select(["K", "S0", "r", "DTE", "tau", "iv_mid"])
        .drop_nulls(["K", "S0", "DTE", "tau", "iv_mid"])
        .filter((pl.col("K") > 0) & (pl.col("S0") > 0) & (pl.col("tau") > 0) & (pl.col("iv_mid") > 0) & (pl.col("iv_mid") < 3.0))
        .unique(subset=["K"])
        .sort("K")
    )
    if clean.height < min_strikes:
        return None

    row0 = clean.row(0, named=True)
    s0 = float(row0["S0"])
    r = float(row0.get("r") or 0.0)
    tau = float(row0["tau"])
    f = max(s0 * np.exp(r * tau), 1e-8)
    strikes = clean["K"].to_numpy().astype(float)
    iv = clean["iv_mid"].to_numpy().astype(float)
    atm_idx = int(np.argmin(np.abs(strikes / f - 1.0)))
    atm_iv = float(iv[atm_idx])
    alpha0 = max(atm_iv * (f ** (1.0 - beta)), 1e-4)
    x0 = np.array([alpha0, -0.3, 0.5], dtype=float)
    lower = np.array([1e-5, -0.999, 1e-5], dtype=float)
    upper = np.array([10.0 * max(alpha0, 1e-4), 0.999, 5.0], dtype=float)

    def residuals(x: np.ndarray) -> np.ndarray:
        pred = hagan_sabr_lognormal_vol(f, strikes, tau, x[0], beta, x[1], x[2])
        return pred - iv

    try:
        fit = least_squares(residuals, x0=x0, bounds=(lower, upper), max_nfev=120, loss="soft_l1")
    except Exception:
        return None
    alpha, rho, nu = [float(item) for item in fit.x]
    fitted = hagan_sabr_lognormal_vol(f, strikes, tau, alpha, beta, rho, nu)
    rmse = float(np.sqrt(np.mean((fitted - iv) ** 2)))
    atm_fit = float(hagan_sabr_lognormal_vol(f, f, tau, alpha, beta, rho, nu))
    iv_95 = float(hagan_sabr_lognormal_vol(f, 0.95 * f, tau, alpha, beta, rho, nu))
    iv_105 = float(hagan_sabr_lognormal_vol(f, 1.05 * f, tau, alpha, beta, rho, nu))
    return {
        "sabr_alpha": alpha,
        "sabr_beta": float(beta),
        "sabr_rho": rho,
        "sabr_nu": nu,
        "sabr_atm_iv": atm_fit,
        "sabr_iv_slope_95_105": iv_95 - iv_105,
        "sabr_curvature_95_105": ((iv_95 + iv_105) / 2.0) - atm_fit,
        "sabr_rmse": rmse,
        "sabr_n_strikes": int(clean.height),
        "sabr_forward": f,
    }


def calibrate_trade_surfaces(
    option_features_path: Path,
    seagull_path: Path,
    output_path: Path,
    beta: float,
    min_strikes: int,
    max_surfaces: Optional[int],
) -> pl.DataFrame:
    seagull = pl.read_parquet(seagull_path)
    needed = seagull.select(["Date", "expiration_date"]).unique().sort(["Date", "expiration_date"])
    if max_surfaces:
        needed = needed.head(int(max_surfaces))
    print(f"SABR surfaces requested: {needed.height}")

    option_scan = pl.scan_csv(option_features_path, try_parse_dates=True)
    option_cols = ["Date", "expiration_date", "S0", "r", "DTE", "tau", "K", "iv_mid"]
    options = option_scan.select(option_cols).join(needed.lazy(), on=["Date", "expiration_date"], how="inner").collect()
    print(f"Option rows used for SABR calibration: {options.height}")

    rows = []
    for idx, surface in enumerate(options.partition_by(["Date", "expiration_date"], as_dict=False), start=1):
        first = surface.row(0, named=True)
        calibrated = calibrate_sabr_surface(surface, beta=beta, min_strikes=min_strikes)
        row = {
            "Date": first["Date"],
            "expiration_date": first["expiration_date"],
            "sabr_fit_ok": calibrated is not None,
        }
        if calibrated is not None:
            row.update(calibrated)
        rows.append(row)
        if idx % 250 == 0:
            print(f"  calibrated {idx}/{needed.height} surfaces")

    out = pl.DataFrame(rows).sort(["Date", "expiration_date"])
    out.write_parquet(output_path)
    ok_rate = float(out.select(pl.col("sabr_fit_ok").mean()).item()) if out.height else 0.0
    print(f"Wrote SABR surface features: {output_path.resolve()} fit_ok={ok_rate:.4f}")
    return out


def add_trade_level_sabr_features(seagull: pl.DataFrame, sabr: pl.DataFrame) -> pl.DataFrame:
    out = seagull.join(sabr, on=["Date", "expiration_date"], how="left")

    def sabr_iv_expr(k_col: str, alias: str) -> pl.Expr:
        return pl.struct(["sabr_forward", k_col, "tau", "sabr_alpha", "sabr_beta", "sabr_rho", "sabr_nu"]).map_elements(
            lambda x: float(
                hagan_sabr_lognormal_vol(
                    x["sabr_forward"],
                    x[k_col],
                    x["tau"],
                    x["sabr_alpha"],
                    x["sabr_beta"],
                    x["sabr_rho"],
                    x["sabr_nu"],
                )
            )
            if all(x.get(col) is not None for col in ["sabr_forward", k_col, "tau", "sabr_alpha", "sabr_beta", "sabr_rho", "sabr_nu"])
            else None,
            return_dtype=pl.Float64,
        ).alias(alias)

    out = out.with_columns(
        sabr_iv_expr("short_put_K", "short_put_sabr_iv"),
        sabr_iv_expr("long_call_K", "long_call_sabr_iv"),
        sabr_iv_expr("protective_put_K", "protective_put_sabr_iv"),
    ).with_columns(
        (pl.col("short_put_iv") - pl.col("short_put_sabr_iv")).alias("short_put_sabr_residual"),
        (pl.col("long_call_iv") - pl.col("long_call_sabr_iv")).alias("long_call_sabr_residual"),
        (pl.col("protective_put_iv") - pl.col("protective_put_sabr_iv")).alias("protective_put_sabr_residual"),
    ).with_columns(
        (pl.col("short_put_sabr_residual") - pl.col("long_call_sabr_residual")).alias("sabr_put_call_residual_gap"),
        (pl.col("protective_put_sabr_residual") - pl.col("short_put_sabr_residual")).alias("sabr_protective_residual_gap"),
        (pl.col("short_put_sabr_iv") - pl.col("sabr_atm_iv")).alias("sabr_put_skew"),
        (pl.col("short_put_sabr_iv") - pl.col("long_call_sabr_iv")).alias("sabr_put_call_gap"),
    )
    return out


def make_rolling_year_splits(df: pl.DataFrame, initial_train_years: int = 8, validation_years: int = 2) -> List[SplitSpec]:
    years = df.select(pl.col("Date").dt.year().alias("year")).unique().sort("year")["year"].to_list()
    first_year = int(min(years))
    last_year = int(max(years))
    specs = []
    train_start = first_year
    while True:
        train_end = train_start + initial_train_years - 1
        val_start = train_end + 1
        val_end = val_start + validation_years - 1
        test_year = val_end + 1
        if test_year > last_year:
            break
        specs.append(SplitSpec(test_year, train_start, train_end, val_start, val_end, test_year))
        train_start += 1
    return specs


def filter_years(df: pl.DataFrame, start_year: int, end_year: int) -> pl.DataFrame:
    year = pl.col("Date").dt.year()
    return df.filter((year >= start_year) & (year <= end_year))


def to_numpy(df: pl.DataFrame, cols: List[str]) -> np.ndarray:
    return df.select(cols).to_numpy().astype(float)


def target_numpy(df: pl.DataFrame, target_col: str) -> np.ndarray:
    return df.select(target_col).to_numpy().reshape(-1).astype(int)


def fit_xgb_classifier(x_train: np.ndarray, y_train: np.ndarray, device: str, seed: int):
    if XGBClassifier is None:
        raise ImportError("xgboost is required for this analysis.")
    imputer = SimpleImputer(strategy="median")
    x_imp = imputer.fit_transform(x_train)
    model = XGBClassifier(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.02,
        reg_lambda=0.05,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        device=device,
        random_state=seed,
        n_jobs=1,
    )
    model.fit(x_imp, y_train)
    return imputer, model


def predict_proba(imputer: SimpleImputer, model, x: np.ndarray) -> np.ndarray:
    return model.predict_proba(imputer.transform(x))[:, 1]


def metric_dict(y: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    clipped = np.clip(pred, 1e-6, 1.0 - 1e-6)
    out = {
        "accuracy": float(accuracy_score(y, (pred >= 0.5).astype(int))),
        "logloss": float(log_loss(y, clipped, labels=[0, 1])),
    }
    out["auc"] = float(roc_auc_score(y, pred)) if len(np.unique(y)) == 2 else np.nan
    return out


def feature_group(feature: str) -> str:
    if feature in SABR_FEATURES or feature.startswith("sabr_") or "_sabr_" in feature:
        return "SABR"
    if feature == "IV_RV_spread":
        return "IV-RV"
    if feature.startswith("strategy_"):
        return "Greeks"
    if feature.startswith("realized_vol") or feature.startswith("ret_") or feature.startswith("drawdown") or feature in {"MA_gap_20_60", "high_vol_dummy", "bear_regime_dummy"}:
        return "Market Regime"
    return "Original Option"


def run_walk_forward_permutation_importance(
    df: pl.DataFrame,
    feature_cols: List[str],
    target_col: str,
    output_dir: Path,
    device: str,
    permutation_repeats: int,
    seed: int,
) -> Tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    model_df = df.drop_nulls([target_col])
    specs = make_rolling_year_splits(model_df, 8, 2)
    print(f"SABR importance walk-forward windows: {len(specs)}")
    importance_rows = []
    metric_rows = []
    rng = np.random.default_rng(seed)

    for spec in specs:
        train = filter_years(model_df, spec.train_start_year, spec.val_end_year)
        test = model_df.filter(pl.col("Date").dt.year() == spec.test_year)
        if train.is_empty() or test.is_empty():
            continue
        x_train = to_numpy(train, feature_cols)
        y_train = target_numpy(train, target_col)
        x_test = to_numpy(test, feature_cols)
        y_test = target_numpy(test, target_col)
        imputer, model = fit_xgb_classifier(x_train, y_train, device=device, seed=seed + int(spec.test_year))
        base_pred = predict_proba(imputer, model, x_test)
        base_metrics = metric_dict(y_test, base_pred)
        metric_rows.append(
            {
                "test_year": spec.test_year,
                "train_start": spec.train_start_year,
                "train_end": spec.val_end_year,
                "test_rows": test.height,
                **base_metrics,
            }
        )
        print(
            f"  {spec.test_year}: AUC={base_metrics['auc']:.4f}, "
            f"logloss={base_metrics['logloss']:.4f}, rows={test.height}"
        )

        for feature_idx, feature in enumerate(feature_cols):
            auc_drops = []
            logloss_increases = []
            for _ in range(max(int(permutation_repeats), 1)):
                x_perm = x_test.copy()
                x_perm[:, feature_idx] = rng.permutation(x_perm[:, feature_idx])
                pred_perm = predict_proba(imputer, model, x_perm)
                perm_metrics = metric_dict(y_test, pred_perm)
                auc_drops.append(base_metrics["auc"] - perm_metrics["auc"])
                logloss_increases.append(perm_metrics["logloss"] - base_metrics["logloss"])
            importance_rows.append(
                {
                    "test_year": spec.test_year,
                    "feature": feature,
                    "feature_group": feature_group(feature),
                    "auc_drop": float(np.nanmean(auc_drops)),
                    "logloss_increase": float(np.nanmean(logloss_increases)),
                    "permutation_repeats": int(permutation_repeats),
                }
            )

    importance = pl.DataFrame(importance_rows)
    metrics = pl.DataFrame(metric_rows)
    if importance.is_empty():
        empty_summary = pl.DataFrame(
            {
                "feature": [],
                "feature_group": [],
                "mean_auc_drop": [],
                "mean_logloss_increase": [],
                "std_auc_drop": [],
                "windows": [],
            }
        )
        empty_group = pl.DataFrame(
            {
                "feature_group": [],
                "sum_mean_auc_drop": [],
                "avg_mean_auc_drop": [],
                "best_feature_auc_drop": [],
                "feature_count": [],
            }
        )
        importance.write_csv(output_dir / "txo_sabr_permutation_importance_by_year.csv")
        empty_summary.write_csv(output_dir / "txo_sabr_feature_importance_summary.csv")
        empty_group.write_csv(output_dir / "txo_sabr_feature_group_importance.csv")
        metrics.write_csv(output_dir / "txo_sabr_model_oos_metrics.csv")
        return empty_summary, empty_group, metrics
    summary = (
        importance.group_by(["feature", "feature_group"])
        .agg(
            pl.mean("auc_drop").alias("mean_auc_drop"),
            pl.mean("logloss_increase").alias("mean_logloss_increase"),
            pl.std("auc_drop").alias("std_auc_drop"),
            pl.len().alias("windows"),
        )
        .sort("mean_auc_drop", descending=True)
    )
    group_summary = (
        summary.group_by("feature_group")
        .agg(
            pl.sum("mean_auc_drop").alias("sum_mean_auc_drop"),
            pl.mean("mean_auc_drop").alias("avg_mean_auc_drop"),
            pl.max("mean_auc_drop").alias("best_feature_auc_drop"),
            pl.len().alias("feature_count"),
        )
        .sort("sum_mean_auc_drop", descending=True)
    )

    importance.write_csv(output_dir / "txo_sabr_permutation_importance_by_year.csv")
    summary.write_csv(output_dir / "txo_sabr_feature_importance_summary.csv")
    group_summary.write_csv(output_dir / "txo_sabr_feature_group_importance.csv")
    metrics.write_csv(output_dir / "txo_sabr_model_oos_metrics.csv")
    return summary, group_summary, metrics


def plot_importance(summary: pl.DataFrame, output_png: Path, top_n: int) -> None:
    if plt is None:
        print("matplotlib is not available; skipped plot.")
        return
    if summary.is_empty():
        print("No feature importance rows to plot.")
        return
    top = summary.head(top_n).sort("mean_auc_drop")
    colors = {
        "SABR": "#f28e2b",
        "IV-RV": "#e15759",
        "Greeks": "#7b4ab2",
        "Market Regime": "#59a14f",
        "Original Option": "#4c78a8",
    }
    fig, ax = plt.subplots(figsize=(11, max(6, 0.35 * top.height)))
    groups = top["feature_group"].to_list()
    ax.barh(
        top["feature"].to_list(),
        top["mean_auc_drop"].to_list(),
        color=[colors.get(group, "#777777") for group in groups],
    )
    ax.set_title("TXO Seagull SABR-Enhanced Feature Importance")
    ax.set_xlabel("Mean OOS AUC Drop After Permutation")
    ax.grid(True, axis="x", alpha=0.25)
    handles = [
        plt.Line2D([0], [0], marker="s", color="w", label=group, markerfacecolor=color, markersize=9)
        for group, color in colors.items()
        if group in set(groups)
    ]
    ax.legend(handles=handles, loc="lower right")
    fig.tight_layout()
    fig.savefig(output_png, dpi=160)
    plt.close(fig)
    print(f"Wrote SABR feature importance plot: {output_png.resolve()}")


def write_markdown_report(
    summary: pl.DataFrame,
    group_summary: pl.DataFrame,
    metrics: pl.DataFrame,
    output_path: Path,
    beta: float,
) -> None:
    avg_auc = metrics.select(pl.mean("auc")).item() if not metrics.is_empty() else np.nan
    avg_logloss = metrics.select(pl.mean("logloss")).item() if not metrics.is_empty() else np.nan
    lines = [
        "# TXO SABR Feature Importance Analysis",
        "",
        f"SABR beta is fixed at `{beta}`. Feature importance is measured by walk-forward out-of-sample permutation importance.",
        "",
        f"Average OOS AUC: `{avg_auc:.4f}`",
        f"Average OOS logloss: `{avg_logloss:.4f}`",
        "",
        "## Top Features",
        "",
        "| Rank | Feature | Group | Mean AUC Drop | Mean Logloss Increase |",
        "|---:|---|---|---:|---:|",
    ]
    for idx, row in enumerate(summary.head(20).to_dicts(), start=1):
        lines.append(
            f"| {idx} | `{row['feature']}` | {row['feature_group']} | "
            f"{float(row['mean_auc_drop']):.6f} | {float(row['mean_logloss_increase']):.6f} |"
        )
    lines.extend(["", "## Feature Groups", "", "| Group | Sum Mean AUC Drop | Average Mean AUC Drop | Feature Count |", "|---|---:|---:|---:|"])
    for row in group_summary.to_dicts():
        lines.append(
            f"| {row['feature_group']} | {float(row['sum_mean_auc_drop']):.6f} | "
            f"{float(row['avg_mean_auc_drop']):.6f} | {int(row['feature_count'])} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "A positive AUC drop means the model became worse after that feature was randomly permuted in the test set. Larger values indicate stronger out-of-sample importance.",
            "SABR features are useful if their permutation drops are comparable to, or larger than, the original option-only predictors such as IV-RV spread, skew, moneyness, and strategy Greeks.",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote SABR markdown report: {output_path.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="SABR feature construction and feature importance for TXO seagull ML.")
    parser.add_argument("--option-features", default="txo_hparam_backtest_outputs/txo_option_only_features.csv")
    parser.add_argument("--seagull-data", default="txo_hparam_backtest_outputs/txo_seagull_features_with_targets.parquet")
    parser.add_argument("--output-dir", default="txo_sabr_analysis_outputs")
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--min-strikes", type=int, default=5)
    parser.add_argument("--max-surfaces", type=int, default=None, help="Optional cap for a quick smoke test.")
    parser.add_argument("--permutation-repeats", type=int, default=5)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--reuse-sabr", action="store_true", help="Reuse existing txo_sabr_surface_features.parquet if available.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    print(f"SABR analysis ML device: {device}")

    sabr_surface_path = output_dir / "txo_sabr_surface_features.parquet"
    if args.reuse_sabr and sabr_surface_path.exists():
        sabr = pl.read_parquet(sabr_surface_path)
        print(f"Reusing SABR surface features: {sabr_surface_path.resolve()}")
    else:
        sabr = calibrate_trade_surfaces(
            Path(args.option_features),
            Path(args.seagull_data),
            sabr_surface_path,
            beta=float(args.beta),
            min_strikes=int(args.min_strikes),
            max_surfaces=args.max_surfaces,
        )

    seagull = pl.read_parquet(args.seagull_data)
    if args.max_surfaces:
        needed = sabr.select(["Date", "expiration_date"]).unique()
        seagull = seagull.join(needed, on=["Date", "expiration_date"], how="inner")
    augmented = add_trade_level_sabr_features(seagull, sabr)
    augmented_path = output_dir / "txo_seagull_features_with_sabr.parquet"
    augmented.write_parquet(augmented_path)
    print(f"Wrote SABR-augmented seagull data: {augmented_path.resolve()} rows={augmented.height}")

    coverage_rows = []
    for col in SABR_FEATURES:
        coverage_rows.append(
            {
                "feature": col,
                "coverage": float(augmented.select(pl.col(col).is_not_null().mean()).item()) if col in augmented.columns else 0.0,
            }
        )
    pl.DataFrame(coverage_rows).write_csv(output_dir / "txo_sabr_feature_coverage.csv")

    feature_cols = [col for col in BASE_RETURN_FEATURES + SABR_FEATURES if col in augmented.columns]
    summary, group_summary, metrics = run_walk_forward_permutation_importance(
        augmented,
        feature_cols,
        target_col="y_good_trade",
        output_dir=output_dir,
        device=device,
        permutation_repeats=int(args.permutation_repeats),
        seed=42,
    )
    plot_importance(summary, output_dir / "txo_sabr_feature_importance.png", top_n=25)
    write_markdown_report(summary, group_summary, metrics, output_dir / "txo_sabr_feature_importance_report.md", beta=float(args.beta))


if __name__ == "__main__":
    main()
