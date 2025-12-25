"""
train_model.py (FINAL XGBOOST MERGED VERSION)
--------------------------------------------
Quarterly Demand Forecasting (Hybrid ML + Baseline) with STRICT Part Mapping

What this FINAL version fixes/ensures:
✅ STRICT part mapping: ONLY parts in Part Mapping used (Gen1 or Gen2)
✅ Robust quarter building (if Quarter missing) using fiscal mapping:
   FQ1: Nov, Dec, Jan | FQ2: Feb, Mar, Apr | FQ3: May, Jun, Jul | FQ4: Aug, Sep, Oct
✅ Prevent groupby row drops due to NaN in BU/Market/Quarter (fills UNKNOWN)
✅ Forecast snapshot features built from Forecast Merged (Reference Date snapshots)
✅ Baseline logic FIXED for “monthly vs quarterly” mismatch:
   - Detects per-quarter snapshot completeness (1/2/3 months)
   - Scales fcst_last/fcst_mean by typical months-per-quarter ratio (robust median)
   - Produces BASELINE_SCALED used in hybrid
✅ XGBoost with TimeSeriesSplit CV + log1p target
✅ Lag + Rolling features are SAFE (no leakage):
   - lag_1/lag_2 computed from past actuals only
   - rolling_mean_3 computed from shift(1).rolling(...) (never equals current ACTUAL due to leakage)
✅ Future lag/rolling features are filled using last known actual history per Gen2
✅ Forecast output never <= 0
✅ Outputs:
   - train_df_with_ml_preds.csv
   - ML_Quarterly_Forecast_Gen2.csv
   - coverage_report_gen2.csv
"""

import os
import logging
import numpy as np
import pandas as pd

from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
from xgboost import XGBRegressor


# ============================================================
# 0) LOGGING
# ============================================================
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


# ============================================================
# 1) PATH CONFIG (PORTABLE)
# ------------------------------------------------------------
# Default layout:
#   project/
#     train_model.py
#     data/
#       raw/
#         Actuals Merged.csv
#         Forecast Merged.csv
#         Part Mapping.xlsx
#       new_outputs/
#
# You can override by setting environment variables:
#   RAW_DATA_DIR, OUTPUT_DIR
# ============================================================
try:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))   # when run as .py
except NameError:
    SCRIPT_DIR = os.getcwd()                                  # when run in notebook

DEFAULT_RAW = os.path.join(SCRIPT_DIR, "data", "raw")
DEFAULT_OUT = os.path.join(SCRIPT_DIR, "data", "outputs")

RAW_DATA_DIR = os.environ.get("RAW_DATA_DIR", DEFAULT_RAW)
OUTPUT_DIR   = os.environ.get("OUTPUT_DIR", DEFAULT_OUT)
os.makedirs(OUTPUT_DIR, exist_ok=True)

actuals_path  = os.path.join(RAW_DATA_DIR, "Actuals Merged.csv")
forecast_path = os.path.join(RAW_DATA_DIR, "Forecast Merged.csv")
partmap_path  = os.path.join(RAW_DATA_DIR, "Part Mapping.xlsx")

logging.info(f"Actuals file : {actuals_path}")
logging.info(f"Forecast file: {forecast_path}")
logging.info(f"Part map file: {partmap_path}")


# ============================================================
# 2) GLOBAL SETTINGS
# ============================================================
RANDOM_STATE = 42
MIN_FORECAST_QTY = 1.0
HYBRID_ALPHA = 0.70
N_ITER = 40


# ============================================================
# 3) HELPERS
# ============================================================
BAD_TOKENS = {"", "nan", "none", "null", "<na>"}


def _is_bad_token(x) -> bool:
    s = str(x).strip().lower()
    return s in BAD_TOKENS


def norm_part(x):
    """Normalize part strings consistently across files."""
    if pd.isna(x):
        return pd.NA
    s = str(x).replace("\u00A0", " ").strip()   # NBSP -> space
    s = " ".join(s.split())                     # collapse multiple spaces
    return s.upper()


def month_to_fq_label(dt: pd.Timestamp):
    """FQ1: Nov,Dec,Jan | FQ2: Feb,Mar,Apr | FQ3: May,Jun,Jul | FQ4: Aug,Sep,Oct"""
    if pd.isna(dt):
        return np.nan
    m = int(dt.month)
    y = int(dt.year)
    if m in (11, 12):
        fy, fq = y + 1, 1
    elif m == 1:
        fy, fq = y, 1
    elif m in (2, 3, 4):
        fy, fq = y, 2
    elif m in (5, 6, 7):
        fy, fq = y, 3
    else:
        fy, fq = y, 4
    return f"FQ{fq}'{str(fy)[-2:]}"


def ensure_quarter(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "Quarter" not in df.columns or df["Quarter"].isna().all():
        if "Month_Year" not in df.columns:
            raise ValueError("Missing Quarter and Month_Year; cannot build Quarter.")
        df["Quarter"] = df["Month_Year"].apply(month_to_fq_label)
    else:
        df["Quarter"] = df["Quarter"].astype("string").str.strip().replace("", pd.NA)
        if "Month_Year" in df.columns:
            df["Quarter"] = df["Quarter"].fillna(df["Month_Year"].apply(month_to_fq_label))
    return df


def fill_dim_nans(df: pd.DataFrame) -> pd.DataFrame:
    """Prevent groupby dropping rows due to NaNs in keys."""
    df = df.copy()
    if "Quarter" in df.columns:
        df["Quarter"] = df["Quarter"].astype("string").str.strip().replace("", pd.NA).fillna("UNKNOWN_QUARTER")
    for c in ["BU", "Market"]:
        if c in df.columns:
            df[c] = df[c].astype("string").str.strip().replace("", pd.NA).fillna("UNKNOWN")
    return df


def quarter_to_index(q: str):
    try:
        q = str(q).strip()
        q_num = int(q.split("'")[0].replace("FQ", ""))
        year = 2000 + int(q.split("'")[1])
        return year * 4 + q_num
    except Exception:
        return np.nan


def quarter_to_fqnum(q: str):
    try:
        q = str(q).strip()
        return int(q.split("'")[0].replace("FQ", ""))
    except Exception:
        return np.nan


def next_quarters(start_q: str, n: int = 4):
    out = []
    try:
        start_q = str(start_q).strip()
        fq = int(start_q.split("'")[0].replace("FQ", ""))
        yy = 2000 + int(start_q.split("'")[1])
        for i in range(n):
            fq_i = fq + i
            y_i = yy
            while fq_i > 4:
                fq_i -= 4
                y_i += 1
            out.append(f"FQ{fq_i}'{str(y_i)[-2:]}")
        return out
    except Exception:
        return [start_q]


def clean_auc(df: pd.DataFrame) -> pd.DataFrame:
    """Optional numeric AUC feature if column exists."""
    df = df.copy()
    if "AUC" in df.columns:
        s = df["AUC"].astype(str).str.replace(r"[\$, ]", "", regex=True).str.strip()
        df["AUC_numeric"] = pd.to_numeric(s, errors="coerce")
        med = df["AUC_numeric"].median()
        df["AUC_numeric"] = df["AUC_numeric"].fillna(med if not np.isnan(med) else 0.0)
    return df


def _hard_clean_gen2(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "Gen2_Feature" in df.columns:
        df["Gen2_Feature"] = df["Gen2_Feature"].astype(str).str.strip()
        df = df[~df["Gen2_Feature"].astype(str).str.lower().isin(BAD_TOKENS)].copy()
    return df


# ============================================================
# 4) LOAD DATA
# ============================================================
actuals = pd.read_csv(actuals_path)
forecast = pd.read_csv(forecast_path)
partmap  = pd.read_excel(partmap_path)

actuals.columns  = actuals.columns.str.strip()
forecast.columns = forecast.columns.str.strip()
partmap.columns  = partmap.columns.str.strip()

# Parse dates robustly
for df in (actuals, forecast):
    if "Reference Date" in df.columns:
        df["Reference Date"] = pd.to_datetime(df["Reference Date"], errors="coerce")
    if "Month_Year" in df.columns:
        df["Month_Year"] = pd.to_datetime(df["Month_Year"], errors="coerce")

# Optional AUC
actuals = clean_auc(actuals)
forecast = clean_auc(forecast)


# ============================================================
# 5) STRICT PART MAPPING FILTER
# ============================================================
if "Gen #1" not in partmap.columns or "Gen #2" not in partmap.columns:
    raise ValueError("Part Mapping.xlsx must contain columns: 'Gen #1' and 'Gen #2'")

pm = partmap[["Gen #1", "Gen #2"]].copy()
pm["Gen #1"] = pm["Gen #1"].apply(norm_part)
pm["Gen #2"] = pm["Gen #2"].apply(norm_part)

# remove bad Gen2 rows
pm = pm.dropna(subset=["Gen #2"]).copy()
pm = pm[~pm["Gen #2"].astype(str).str.lower().isin(BAD_TOKENS)].copy()

allowed_gen2 = set(pm["Gen #2"].unique().tolist())
allowed_gen1 = set(pm["Gen #1"].dropna().unique().tolist())
allowed_gen1 = {x for x in allowed_gen1 if str(x).strip().lower() not in BAD_TOKENS}
allowed_parts = allowed_gen1.union(allowed_gen2)

pm_map = pm.dropna(subset=["Gen #1"]).copy()
pm_map = pm_map[~pm_map["Gen #1"].astype(str).str.lower().isin(BAD_TOKENS)].copy()
gen_map = pm_map.set_index("Gen #1")["Gen #2"].to_dict()


def strict_filter_and_map(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "Feature Value" not in df.columns:
        raise ValueError("Missing column: Feature Value")

    df["Feature Value"] = df["Feature Value"].apply(norm_part)

    # keep only mapped parts
    df = df[df["Feature Value"].isin(allowed_parts)].copy()

    # map Gen1 -> Gen2
    df["Gen2_Feature"] = df["Feature Value"].map(gen_map)
    df["Gen2_Feature"] = df["Gen2_Feature"].fillna(df["Feature Value"]).apply(norm_part)

    # keep only valid Gen2
    df = df[df["Gen2_Feature"].isin(allowed_gen2)].copy()
    df = df[~df["Gen2_Feature"].astype(str).str.lower().isin(BAD_TOKENS)].copy()
    return df


actuals_g  = strict_filter_and_map(actuals)
forecast_g = strict_filter_and_map(forecast)


# ============================================================
# 6) QUARTER MAPPING + DIM FILL
# ============================================================
actuals_g  = fill_dim_nans(ensure_quarter(actuals_g))
forecast_g = fill_dim_nans(ensure_quarter(forecast_g))

for name, df in [("actuals", actuals_g), ("forecast", forecast_g)]:
    if "QUANTITY" not in df.columns:
        raise ValueError(f"QUANTITY column not found in {name}")


# ============================================================
# 7) QUARTER AGGREGATION
# ============================================================
keys_actual = [c for c in ["Gen2_Feature", "BU", "Market", "Quarter"] if c in actuals_g.columns]
actuals_quarter = (
    actuals_g.groupby(keys_actual, as_index=False)["QUANTITY"]
    .sum()
    .rename(columns={"QUANTITY": "ACTUAL_QTY"})
)

keys_fcst = [c for c in ["Gen2_Feature", "BU", "Market", "Quarter", "Reference Date"] if c in forecast_g.columns]
try:
    fcst_quarter_snap = (
        forecast_g.groupby(keys_fcst, as_index=False, dropna=False)["QUANTITY"]
        .sum()
        .rename(columns={"QUANTITY": "FCST_QTY"})
    )
except TypeError:
    fcst_quarter_snap = (
        forecast_g.groupby(keys_fcst, as_index=False)["QUANTITY"]
        .sum()
        .rename(columns={"QUANTITY": "FCST_QTY"})
    )


# ============================================================
# 8) SNAPSHOT FEATURES (VOLATILITY, TREND)
# ============================================================
def build_forecast_features(df: pd.DataFrame) -> pd.DataFrame:
    if "Reference Date" not in df.columns:
        raise ValueError("Forecast data needs Reference Date for snapshot features.")

    df = df.copy().sort_values("Reference Date")
    group_cols = [c for c in ["Gen2_Feature", "BU", "Market", "Quarter"] if c in df.columns]

    try:
        groups = df.groupby(group_cols, dropna=False)
    except TypeError:
        groups = df.groupby(group_cols)

    rows = []
    for key, grp in groups:
        grp = grp.sort_values("Reference Date")
        first = float(grp.iloc[0]["FCST_QTY"])
        last  = float(grp.iloc[-1]["FCST_QTY"])

        rec = {}
        if len(group_cols) == 1:
            rec[group_cols[0]] = key
        else:
            for col, val in zip(group_cols, key if isinstance(key, tuple) else (key,)):
                rec[col] = val

        rec.update({
            "fcst_first": first,
            "fcst_last": last,
            "fcst_mean": float(grp["FCST_QTY"].mean()),
            "fcst_std": float(grp["FCST_QTY"].std(ddof=0)) if len(grp) > 1 else 0.0,
            "fcst_min": float(grp["FCST_QTY"].min()),
            "fcst_max": float(grp["FCST_QTY"].max()),
            "fcst_n_snapshots": int(len(grp)),
            "fcst_trend": last - first
        })
        rows.append(rec)

    out = pd.DataFrame(rows)
    if "Gen2_Feature" in out.columns:
        out["Gen2_Feature"] = out["Gen2_Feature"].astype(str).str.strip()
        out = out[~out["Gen2_Feature"].apply(_is_bad_token)].copy()
    return out


fcst_features = build_forecast_features(fcst_quarter_snap)


# ============================================================
# 9) TRAIN DATASET (ONLY WHERE ACTUAL EXISTS)
# ============================================================
merge_keys = [c for c in ["Gen2_Feature", "BU", "Market", "Quarter"]
              if c in fcst_features.columns and c in actuals_quarter.columns]
if not merge_keys:
    merge_keys = ["Gen2_Feature", "Quarter"]

train_df = fcst_features.merge(actuals_quarter, on=merge_keys, how="left")
train_df = train_df[~train_df["ACTUAL_QTY"].isna()].copy()

train_df["Quarter_index"] = train_df["Quarter"].apply(quarter_to_index)
train_df["FQ_num"] = train_df["Quarter"].apply(quarter_to_fqnum)

# Historical stats per Gen2
hist_mean = (
    actuals_quarter.groupby("Gen2_Feature", as_index=False)["ACTUAL_QTY"]
    .mean()
    .rename(columns={"ACTUAL_QTY": "hist_actual_mean"})
)
hist_last = (
    actuals_quarter.sort_values("Quarter")
    .groupby("Gen2_Feature", as_index=False)
    .tail(1)[["Gen2_Feature", "ACTUAL_QTY"]]
    .rename(columns={"ACTUAL_QTY": "hist_actual_last"})
)
hist_stats = hist_mean.merge(hist_last, on="Gen2_Feature", how="left")
train_df = train_df.merge(hist_stats, on="Gen2_Feature", how="left")


# ============================================================
# 10) BASELINE SCALING FIX (Monthly vs Quarter mismatch)
# ------------------------------------------------------------
# We infer typical number of months present per (Gen2/BU/Market/Quarter/ReferenceDate)
# and use a robust median to scale fcst_last/fcst_mean into “quarter-ish” baseline.
# ============================================================
def compute_months_per_quarter_ratio(forecast_g: pd.DataFrame):
    if "Month_Year" not in forecast_g.columns or "Reference Date" not in forecast_g.columns or "Quarter" not in forecast_g.columns:
        return 1.0

    keys = [c for c in ["Gen2_Feature", "BU", "Market", "Quarter", "Reference Date"] if c in forecast_g.columns]
    tmp = forecast_g.copy()
    tmp["Month_Year"] = pd.to_datetime(tmp["Month_Year"], errors="coerce")

    # count distinct months within each quarter snapshot
    g = tmp.groupby(keys, dropna=False)["Month_Year"].nunique().rename("n_months").reset_index()

    # typical months-per-quarter in data (1..3)
    # robust: median over all snapshots, then clamp to [1,3]
    ratio = float(g["n_months"].median()) if len(g) else 1.0
    if not np.isfinite(ratio):
        ratio = 1.0
    ratio = max(1.0, min(3.0, ratio))
    return ratio


MONTHS_PER_QUARTER_RATIO = compute_months_per_quarter_ratio(forecast_g)
logging.info(f"Inferred months-per-quarter ratio (median): {MONTHS_PER_QUARTER_RATIO:.2f}")

# Scale snapshot features into a baseline
train_df["BASELINE_SCALED"] = train_df["fcst_last"] * MONTHS_PER_QUARTER_RATIO
# if fcst_last missing/0 -> try mean
train_df["BASELINE_SCALED"] = np.where(
    (pd.to_numeric(train_df["BASELINE_SCALED"], errors="coerce").fillna(0) <= 0),
    train_df["fcst_mean"] * MONTHS_PER_QUARTER_RATIO,
    train_df["BASELINE_SCALED"]
)
# fallback to historical stats
train_df["BASELINE_SCALED"] = np.where(
    (pd.to_numeric(train_df["BASELINE_SCALED"], errors="coerce").fillna(0) <= 0),
    train_df["hist_actual_mean"],
    train_df["BASELINE_SCALED"]
)
train_df["BASELINE_SCALED"] = np.where(
    (pd.to_numeric(train_df["BASELINE_SCALED"], errors="coerce").fillna(0) <= 0),
    train_df["hist_actual_last"],
    train_df["BASELINE_SCALED"]
)
train_df["BASELINE_SCALED"] = pd.to_numeric(train_df["BASELINE_SCALED"], errors="coerce").fillna(MIN_FORECAST_QTY)
train_df["BASELINE_SCALED"] = np.maximum(train_df["BASELINE_SCALED"].values, MIN_FORECAST_QTY)


# ============================================================
# 11) FEATURE ENGINEERING (SAFE LAG/ROLLING)
# ============================================================
feature_cols = [
    "fcst_first", "fcst_last", "fcst_mean", "fcst_std",
    "fcst_min", "fcst_max", "fcst_n_snapshots", "fcst_trend",
    "Quarter_index", "FQ_num",
    "BASELINE_SCALED",
]

# optional AUC
if "AUC_numeric" in train_df.columns:
    feature_cols.append("AUC_numeric")

# one-hot BU/Market
for cat in ["BU", "Market"]:
    if cat in train_df.columns:
        d = pd.get_dummies(train_df[cat].astype(str), prefix=cat, dummy_na=True)
        train_df = pd.concat([train_df, d], axis=1)
        feature_cols.extend(d.columns.tolist())

# sort for time features
train_df = train_df.sort_values(["Gen2_Feature", "Quarter_index"]).reset_index(drop=True)

# SAFE lags (past actual only)
train_df["lag_1"] = train_df.groupby("Gen2_Feature")["ACTUAL_QTY"].shift(1)
train_df["lag_2"] = train_df.groupby("Gen2_Feature")["ACTUAL_QTY"].shift(2)
train_df[["lag_1", "lag_2"]] = train_df[["lag_1", "lag_2"]].fillna(0.0)
feature_cols.extend(["lag_1", "lag_2"])

# SAFE rolling mean (NO leakage): shift(1) then rolling
train_df["rolling_mean_3"] = (
    train_df.groupby("Gen2_Feature")["ACTUAL_QTY"]
    .transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean())
    .fillna(0.0)
)
feature_cols.append("rolling_mean_3")

# season dummies from FQ_num
season_dummies = pd.get_dummies(train_df["FQ_num"], prefix="season")
train_df = pd.concat([train_df, season_dummies], axis=1)
feature_cols.extend(season_dummies.columns.tolist())

X = train_df[feature_cols].replace([np.inf, -np.inf], 0).fillna(0).astype(float)
y = np.log1p(train_df["ACTUAL_QTY"].astype(float))  # log target


# ============================================================
# 12) MODEL TRAINING (XGBOOST + TimeSeriesSplit CV)
# ============================================================
tscv = TimeSeriesSplit(n_splits=5)

param_grid = {
    "n_estimators": [200, 400, 600, 900],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "max_depth": [3, 5, 7, 9],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "min_child_weight": [1, 2, 5],
    "reg_alpha": [0.0, 0.01, 0.1],
    "reg_lambda": [1.0, 1.5, 2.0],
}

base_model = XGBRegressor(
    random_state=RANDOM_STATE,
    objective="reg:squarederror",
    tree_method="hist",
    n_jobs=-1
)

search = RandomizedSearchCV(
    base_model,
    param_distributions=param_grid,
    scoring="neg_mean_absolute_error",
    n_iter=N_ITER,
    cv=tscv,
    verbose=1,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

logging.info("Running Hyperparameter Tuning...")
search.fit(X, y)
model = search.best_estimator_
logging.info(f"Best Params: {search.best_params_}")


# ============================================================
# 13) VALIDATION (LAST TIME SPLIT)
# ============================================================
train_idx, val_idx = list(tscv.split(X))[-1]
X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

val_pred = np.expm1(model.predict(X_val))
y_val_orig = np.expm1(y_val)

logging.info("=== Validation (Raw ML) ===")
logging.info(f"MAE : {mean_absolute_error(y_val_orig, val_pred)}")
logging.info(f"RMSE: {np.sqrt(mean_squared_error(y_val_orig, val_pred))}")
logging.info(f"MAPE: {mean_absolute_percentage_error(y_val_orig, val_pred)}")


# ============================================================
# 14) SAVE TRAIN OUTPUT (HYBRID)
# ============================================================
X_train_full = train_df[feature_cols].replace([np.inf, -np.inf], 0).fillna(0).astype(float)
ml_train_raw = np.expm1(model.predict(X_train_full))

baseline_safe_train = train_df["BASELINE_SCALED"].copy()
baseline_safe_train = pd.to_numeric(baseline_safe_train, errors="coerce").fillna(MIN_FORECAST_QTY)
baseline_safe_train = np.maximum(baseline_safe_train.values, MIN_FORECAST_QTY)

hybrid_train = HYBRID_ALPHA * ml_train_raw + (1 - HYBRID_ALPHA) * baseline_safe_train
hybrid_train = np.maximum(hybrid_train, MIN_FORECAST_QTY)

train_df["ML_PRED_TRAIN_RAW"] = ml_train_raw
train_df["ML_PRED_TRAIN"] = hybrid_train

train_out_path = os.path.join(OUTPUT_DIR, "train_df_with_ml_preds.csv")
train_df.to_csv(train_out_path, index=False)
logging.info(f"Saved: {train_out_path}")


# ============================================================
# 15) FUTURE UNIVERSE (ROBUST)
# ------------------------------------------------------------
# Include all Gen2 + all forecast quarters.
# Fill lag/rolling using last known actual history per Gen2.
# ============================================================
actual_pairs = actuals_quarter[merge_keys].drop_duplicates().copy()
fcst_pairs   = fcst_features[merge_keys].drop_duplicates().copy()

tmp = fcst_pairs.merge(actual_pairs.assign(_has_actual=1), on=merge_keys, how="left")
future_mask = tmp["_has_actual"].isna().values
future_base = fcst_features.loc[future_mask].copy()

future_quarters = sorted(fcst_features["Quarter"].dropna().unique().tolist())
if len(future_quarters) == 1:
    future_quarters = next_quarters(future_quarters[0], n=4)

dim_cols = [c for c in ["BU", "Market"] if c in fcst_features.columns]
allowed_gen2_clean = sorted([g for g in allowed_gen2 if not _is_bad_token(g)])

if dim_cols:
    gen2_dim = fcst_features[["Gen2_Feature"] + dim_cols].drop_duplicates().copy()
    gen2_dim = _hard_clean_gen2(gen2_dim)

    present_gen2 = set(gen2_dim["Gen2_Feature"].unique().tolist())
    missing_gen2 = [g for g in allowed_gen2_clean if g not in present_gen2]
    if missing_gen2:
        dummy = pd.DataFrame({"Gen2_Feature": missing_gen2})
        for c in dim_cols:
            dummy[c] = "ALL"
        gen2_dim = pd.concat([gen2_dim, dummy], ignore_index=True)

    universe = (
        gen2_dim.assign(_k=1)
        .merge(pd.DataFrame({"Quarter": future_quarters, "_k": 1}), on="_k", how="outer")
        .drop(columns=["_k"])
    )
else:
    universe = pd.DataFrame({"Gen2_Feature": allowed_gen2_clean})
    universe = universe.assign(_k=1).merge(pd.DataFrame({"Quarter": future_quarters, "_k": 1}), on="_k", how="outer").drop(columns=["_k"])

universe = _hard_clean_gen2(universe)

join_cols = ["Gen2_Feature", "Quarter"] + dim_cols
future_df = universe.merge(fcst_features, on=join_cols, how="left")
future_df = future_df.merge(hist_stats, on="Gen2_Feature", how="left")

future_df["Quarter_index"] = future_df["Quarter"].apply(quarter_to_index)
future_df["FQ_num"] = future_df["Quarter"].apply(quarter_to_fqnum)

# Baseline scaled for future (same logic)
future_df["BASELINE_SCALED"] = pd.to_numeric(future_df.get("fcst_last", 0), errors="coerce") * MONTHS_PER_QUARTER_RATIO
future_df["BASELINE_SCALED"] = np.where(
    (pd.to_numeric(future_df["BASELINE_SCALED"], errors="coerce").fillna(0) <= 0),
    pd.to_numeric(future_df.get("fcst_mean", 0), errors="coerce") * MONTHS_PER_QUARTER_RATIO,
    future_df["BASELINE_SCALED"]
)
future_df["BASELINE_SCALED"] = np.where(
    (pd.to_numeric(future_df["BASELINE_SCALED"], errors="coerce").fillna(0) <= 0),
    future_df["hist_actual_mean"],
    future_df["BASELINE_SCALED"]
)
future_df["BASELINE_SCALED"] = np.where(
    (pd.to_numeric(future_df["BASELINE_SCALED"], errors="coerce").fillna(0) <= 0),
    future_df["hist_actual_last"],
    future_df["BASELINE_SCALED"]
)
future_df["BASELINE_SCALED"] = pd.to_numeric(future_df["BASELINE_SCALED"], errors="coerce").fillna(MIN_FORECAST_QTY)
future_df["BASELINE_SCALED"] = np.maximum(future_df["BASELINE_SCALED"].values, MIN_FORECAST_QTY)

# One-hot BU/Market
for cat in ["BU", "Market"]:
    if cat in future_df.columns:
        d = pd.get_dummies(future_df[cat].astype(str), prefix=cat, dummy_na=True)
        future_df = pd.concat([future_df, d], axis=1)

# season dummies for future
season_dummies_f = pd.get_dummies(future_df["FQ_num"], prefix="season")
future_df = pd.concat([future_df, season_dummies_f], axis=1)

# ---- Fill lag/rolling using last known actual history per Gen2 (safe) ----
# Build per-Gen2 history array from actuals_quarter (quarterly actuals)
hist_q = actuals_quarter.copy()
hist_q["Quarter_index"] = hist_q["Quarter"].apply(quarter_to_index)
hist_q = hist_q.sort_values(["Gen2_Feature", "Quarter_index"])

last_actual = hist_q.groupby("Gen2_Feature")["ACTUAL_QTY"].last()
last2_actual = hist_q.groupby("Gen2_Feature")["ACTUAL_QTY"].nth(-2)  # may be missing
roll3_actual = (
    hist_q.groupby("Gen2_Feature")["ACTUAL_QTY"]
    .apply(lambda s: s.tail(3).mean())
)

future_df["lag_1"] = future_df["Gen2_Feature"].map(last_actual).fillna(0.0)
future_df["lag_2"] = future_df["Gen2_Feature"].map(last2_actual).fillna(0.0)
future_df["rolling_mean_3"] = future_df["Gen2_Feature"].map(roll3_actual).fillna(0.0)

# Ensure all train feature columns exist in future
for c in feature_cols:
    if c not in future_df.columns:
        future_df[c] = 0

# Fill numeric snapshot features
num_fill = {
    "fcst_first": 0, "fcst_last": 0, "fcst_mean": 0, "fcst_std": 0,
    "fcst_min": 0, "fcst_max": 0, "fcst_n_snapshots": 0, "fcst_trend": 0,
    "Quarter_index": 0, "FQ_num": 0
}
for c, v in num_fill.items():
    if c in future_df.columns:
        future_df[c] = pd.to_numeric(future_df[c], errors="coerce").fillna(v)

X_future = future_df[feature_cols].replace([np.inf, -np.inf], 0).fillna(0).astype(float)
ml_future_raw = np.expm1(model.predict(X_future))

baseline_safe = pd.to_numeric(future_df["BASELINE_SCALED"], errors="coerce").fillna(MIN_FORECAST_QTY)
baseline_safe = np.maximum(baseline_safe.values, MIN_FORECAST_QTY)

hybrid_future = HYBRID_ALPHA * ml_future_raw + (1 - HYBRID_ALPHA) * baseline_safe
hybrid_future = np.maximum(hybrid_future, MIN_FORECAST_QTY)

future_df["ML_FORECAST_QTY"] = hybrid_future

future_df["FORECAST_SOURCE"] = "ML"
missing_snap = (
    (pd.to_numeric(future_df.get("fcst_last", 0), errors="coerce").fillna(0) == 0) &
    (pd.to_numeric(future_df.get("fcst_mean", 0), errors="coerce").fillna(0) == 0) &
    (pd.to_numeric(future_df.get("fcst_n_snapshots", 0), errors="coerce").fillna(0) == 0)
)
future_df.loc[missing_snap, "FORECAST_SOURCE"] = "HISTORICAL_FALLBACK"


# ============================================================
# 16) SAVE FUTURE OUTPUT + COVERAGE
# ============================================================
out_cols = [c for c in ["Gen2_Feature", "BU", "Market", "Quarter", "ML_FORECAST_QTY", "FORECAST_SOURCE"] if c in future_df.columns]
future_out = _hard_clean_gen2(future_df[out_cols].copy())

future_out["ML_FORECAST_QTY"] = pd.to_numeric(future_out["ML_FORECAST_QTY"], errors="coerce").fillna(MIN_FORECAST_QTY)
future_out["ML_FORECAST_QTY"] = np.maximum(future_out["ML_FORECAST_QTY"].values, MIN_FORECAST_QTY)

future_out_path = os.path.join(OUTPUT_DIR, "ML_Quarterly_Forecast_Gen2.csv")
future_out.to_csv(future_out_path, index=False)
logging.info(f"Saved: {future_out_path}")

hist_gen2 = set(train_df["Gen2_Feature"].astype(str).str.strip().unique().tolist())
future_gen2 = set(future_out["Gen2_Feature"].astype(str).str.strip().unique().tolist())
hist_gen2 = {g for g in hist_gen2 if not _is_bad_token(g)}
future_gen2 = {g for g in future_gen2 if not _is_bad_token(g)}

coverage = pd.DataFrame({"Gen2_Feature": allowed_gen2_clean})
coverage["in_historical"] = coverage["Gen2_Feature"].isin(hist_gen2)
coverage["in_future_output"] = coverage["Gen2_Feature"].isin(future_gen2)

coverage_out_path = os.path.join(OUTPUT_DIR, "coverage_report_gen2.csv")
coverage.to_csv(coverage_out_path, index=False)
logging.info(f"Saved: {coverage_out_path}")

logging.info("=== DONE ===")
