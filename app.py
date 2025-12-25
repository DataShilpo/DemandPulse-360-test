# app.py (FINAL ENHANCED)
import os
import io
import datetime as dt
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.units import cm


# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="DemandPulse 360",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================
# THEME-STYLE HELPERS (HTML)
# =========================
def hero(title: str, subtitle: str):
    st.markdown(
        f"""
        <div style="
            padding: 18px 18px 14px 18px;
            border-radius: 18px;
            background: linear-gradient(90deg, rgba(79,70,229,0.14), rgba(16,185,129,0.14));
            border: 1px solid rgba(99,102,241,0.18);
            margin-bottom: 12px;">
            <div style="font-size: 28px; font-weight: 800; color: #0F172A;">{title}</div>
            <div style="font-size: 14px; opacity: 0.9; color: #334155; margin-top: 4px;">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def section_title(txt: str, emoji=""):
    st.markdown(
        f"""
        <div style="margin-top: 4px; margin-bottom: 6px;">
            <span style="font-size: 18px; font-weight: 800; color:#0F172A;">{emoji} {txt}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

def info_banner(text: str, kind="info"):
    colors = {
        "info": ("#0EA5E9", "rgba(14,165,233,0.10)"),
        "success": ("#10B981", "rgba(16,185,129,0.10)"),
        "warn": ("#F59E0B", "rgba(245,158,11,0.12)"),
        "danger": ("#EF4444", "rgba(239,68,68,0.12)"),
        "violet": ("#6366F1", "rgba(99,102,241,0.10)"),
    }
    border, bg = colors.get(kind, colors["info"])
    st.markdown(
        f"""
        <div style="
            padding: 10px 12px;
            border-radius: 14px;
            background: {bg};
            border: 1px solid {border};
            color: #0F172A;
            margin: 10px 0;">
            {text}
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================
# CONSTANTS / PATHS
# =========================
DEFAULT_OUTPUT_DIR = os.path.join("data", "outputs")

TRAIN_FILE = "train_df_with_ml_preds.csv"
FUTURE_FILE = "ML_Quarterly_Forecast_Gen2.csv"
COV_FILE = "coverage_report_gen2.csv"

# optional comparison files
MODEL1_TRAIN_FILE = "train_df_with_ml_preds_model1.csv"
MODEL2_TRAIN_FILE = "train_df_with_ml_preds_model2.csv"

MIN_FORECAST_QTY = 1.0


# =========================
# SESSION STATE INIT
# =========================
def _init_state():
    defaults = {
        "output_dir": DEFAULT_OUTPUT_DIR,
        "selected_gen2": "ALL",
        "selected_bu": "ALL",
        "selected_market": "ALL",
        "selected_quarter": "ALL",
        "scenario_multiplier": 1.0,
        "last_action": "",
        "uploaded_mode": False,

        # loaded dfs
        "train_df": None,
        "future_df": None,
        "cov_df": None,

        # model comparison dfs
        "train_model0": None,  # current
        "train_model1": None,
        "train_model2": None,

        # upload comparison mode
        "up_train_m1": None,
        "up_train_m2": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# =========================
# UTILS
# =========================
def safe_read_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path)
    for c in df.columns:
        if df[c].dtype == "object":
            df[c] = df[c].astype(str).str.strip()
    return df

@st.cache_data(show_spinner=False)
def load_outputs(output_dir: str):
    train_df = safe_read_csv(os.path.join(output_dir, TRAIN_FILE))
    future_df = safe_read_csv(os.path.join(output_dir, FUTURE_FILE))
    cov_df = safe_read_csv(os.path.join(output_dir, COV_FILE))

    # normalize numerics
    for df in [train_df, future_df]:
        if df is None or df.empty:
            continue
        for col in ["ACTUAL_QTY", "ML_PRED_TRAIN", "ML_PRED_TRAIN_RAW", "fcst_last", "fcst_mean", "BASELINE_SCALED", "ML_FORECAST_QTY"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

    return train_df, future_df, cov_df

@st.cache_data(show_spinner=False)
def load_comparison_models(output_dir: str):
    m0 = safe_read_csv(os.path.join(output_dir, TRAIN_FILE))
    m1 = safe_read_csv(os.path.join(output_dir, MODEL1_TRAIN_FILE))
    m2 = safe_read_csv(os.path.join(output_dir, MODEL2_TRAIN_FILE))

    for df in [m0, m1, m2]:
        if df is None or df.empty:
            continue
        for col in ["ACTUAL_QTY", "ML_PRED_TRAIN", "BASELINE_SCALED", "fcst_last"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

    return m0, m1, m2

def filter_df(df: pd.DataFrame, gen2, bu, market, quarter):
    if df is None or df.empty:
        return df
    out = df.copy()
    if gen2 != "ALL" and "Gen2_Feature" in out.columns:
        out = out[out["Gen2_Feature"] == gen2]
    if bu != "ALL" and "BU" in out.columns:
        out = out[out["BU"] == bu]
    if market != "ALL" and "Market" in out.columns:
        out = out[out["Market"] == market]
    if quarter != "ALL" and "Quarter" in out.columns:
        out = out[out["Quarter"] == quarter]
    return out

def smape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred))
    denom = np.where(denom == 0, 1.0, denom)
    return float(np.mean(2 * np.abs(y_pred - y_true) / denom) * 100)

def mape_safe(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.where(y_true == 0, np.nan, y_true)
    out = np.abs((y_true - y_pred) / denom)
    return float(np.nanmean(out) * 100)

def plot_forecast_trend(df: pd.DataFrame, title: str, value_col="ML_FORECAST_QTY"):
    if df is None or df.empty or "Quarter" not in df.columns:
        st.info("No data for chart.")
        return None

    tmp = df.copy()
    if "Quarter_index" in tmp.columns:
        tmp = tmp.sort_values("Quarter_index")
    else:
        tmp = tmp.sort_values("Quarter")

    if value_col not in tmp.columns:
        st.info(f"{value_col} not found.")
        return None

    x = tmp["Quarter"].astype(str).tolist()
    y = tmp[value_col].astype(float).values

    fig = plt.figure()
    plt.plot(x, y, marker="o")
    plt.xticks(rotation=45, ha="right")
    plt.title(title)
    plt.ylabel(value_col)
    plt.tight_layout()
    st.pyplot(fig)
    return fig

def fig_to_png_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()

def make_pdf_report(kpis: dict, fig_png: bytes, table_df: pd.DataFrame, title="DemandPulse 360 Report") -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    width, height = A4

    y = height - 2 * cm
    c.setFont("Helvetica-Bold", 16)
    c.drawString(2 * cm, y, title)
    y -= 0.8 * cm

    c.setFont("Helvetica", 10)
    c.drawString(2 * cm, y, f"Generated: {dt.datetime.now().strftime('%Y-%m-%d %H:%M')}")
    y -= 1.0 * cm

    c.setFont("Helvetica-Bold", 12)
    c.drawString(2 * cm, y, "KPIs")
    y -= 0.6 * cm

    c.setFont("Helvetica", 10)
    for k, v in kpis.items():
        c.drawString(2 * cm, y, f"- {k}: {v}")
        y -= 0.45 * cm
        if y < 4 * cm:
            c.showPage()
            y = height - 2 * cm

    if fig_png:
        try:
            from reportlab.lib.utils import ImageReader
            img = ImageReader(io.BytesIO(fig_png))
            y -= 0.2 * cm
            c.setFont("Helvetica-Bold", 12)
            c.drawString(2 * cm, y, "Trend Chart")
            y -= 0.4 * cm
            img_w = width - 4 * cm
            img_h = 7.5 * cm
            c.drawImage(img, 2 * cm, y - img_h, width=img_w, height=img_h, preserveAspectRatio=True, mask="auto")
            y -= (img_h + 0.8 * cm)
        except Exception:
            pass

    if table_df is not None and not table_df.empty:
        c.setFont("Helvetica-Bold", 12)
        c.drawString(2 * cm, y, "Data Snapshot (top rows)")
        y -= 0.6 * cm
        c.setFont("Helvetica", 8)

        show = table_df.head(18).copy()
        show = show.iloc[:, :8]
        cols = list(show.columns)

        c.drawString(2 * cm, y, " | ".join([str(x) for x in cols]))
        y -= 0.4 * cm

        for _, r in show.iterrows():
            row_txt = " | ".join([str(r[col]) for col in cols])
            c.drawString(2 * cm, y, row_txt[:140])
            y -= 0.35 * cm
            if y < 2.5 * cm:
                c.showPage()
                y = height - 2 * cm
                c.setFont("Helvetica", 8)

    c.showPage()
    c.save()
    buf.seek(0)
    return buf.read()


# =========================
# AUTO-DETECT MISSING GEN2 REASONS
# =========================
def detect_missing_gen2_reasons(cov_df, train_df, future_df):
    """
    If a Gen2 is missing in historical output, try to explain why:
    - No ACTUAL rows exist for that Gen2 (actuals coverage issue)
    - Train file exists but filtered out (merge granularity / missing fcst features)
    - Future exists but historical doesn't => likely no actuals in training window
    """
    if cov_df is None or cov_df.empty or "Gen2_Feature" not in cov_df.columns:
        return pd.DataFrame()

    out = cov_df.copy()
    out["reason"] = ""

    # helpers
    train_gen2 = set(train_df["Gen2_Feature"].dropna().astype(str).unique()) if train_df is not None and not train_df.empty and "Gen2_Feature" in train_df.columns else set()
    future_gen2 = set(future_df["Gen2_Feature"].dropna().astype(str).unique()) if future_df is not None and not future_df.empty and "Gen2_Feature" in future_df.columns else set()

    for i, r in out.iterrows():
        g = str(r["Gen2_Feature"]).strip()
        in_hist = bool(r["in_historical"]) if "in_historical" in out.columns else (g in train_gen2)
        in_future = bool(r["in_future_output"]) if "in_future_output" in out.columns else (g in future_gen2)

        if in_hist:
            out.at[i, "reason"] = "OK (present in historical training output)"
            continue

        # missing in historical
        if (not in_hist) and in_future:
            # common pattern: forecast exists but actuals missing => cannot train row
            out.at[i, "reason"] = "Missing ACTUAL coverage for this Gen2 (forecast exists but no historical actual rows matched training granularity)"
        elif (not in_hist) and (not in_future):
            out.at[i, "reason"] = "Not present in both historical and future outputs (check Part Mapping ↔ Forecast/Actual coverage)"
        else:
            out.at[i, "reason"] = "Missing in historical (unknown). Check merge_keys granularity (Gen2/BU/Market/Quarter) and fcst feature availability."

    # focus only problem rows first
    if "in_historical" in out.columns:
        out = out.sort_values(["in_historical", "in_future_output"], ascending=[True, False])
    return out


# =========================
# SIDEBAR (Controls + Data)
# =========================
with st.sidebar:
    st.title("🎛️ DemandPulse Controls")
    st.caption("Clean filters + fast exploration")

    st.session_state["uploaded_mode"] = st.toggle("Use file upload (instead of repo data)", value=st.session_state["uploaded_mode"])

    if st.session_state["uploaded_mode"]:
        st.caption("Upload required output CSVs + optional model comparison CSVs")

        up_train = st.file_uploader("train_df_with_ml_preds.csv", type=["csv"], key="up_train")
        up_future = st.file_uploader("ML_Quarterly_Forecast_Gen2.csv", type=["csv"], key="up_future")
        up_cov = st.file_uploader("coverage_report_gen2.csv", type=["csv"], key="up_cov")

        st.divider()
        st.caption("Optional: model comparison train files")
        up_m1 = st.file_uploader("train_df_with_ml_preds_model1.csv (optional)", type=["csv"], key="up_train_m1")
        up_m2 = st.file_uploader("train_df_with_ml_preds_model2.csv (optional)", type=["csv"], key="up_train_m2")

        if up_train and up_future and up_cov:
            train_df = pd.read_csv(up_train)
            future_df = pd.read_csv(up_future)
            cov_df = pd.read_csv(up_cov)

            # store
            st.session_state["train_df"] = train_df
            st.session_state["future_df"] = future_df
            st.session_state["cov_df"] = cov_df

            # model comparison store
            st.session_state["train_model0"] = train_df
            st.session_state["train_model1"] = pd.read_csv(up_m1) if up_m1 else pd.DataFrame()
            st.session_state["train_model2"] = pd.read_csv(up_m2) if up_m2 else pd.DataFrame()

            st.success("Uploaded outputs loaded.")
        else:
            st.info("Upload all 3 required files to proceed.")
    else:
        output_dir = st.text_input("Output folder", value=st.session_state["output_dir"])
        st.session_state["output_dir"] = output_dir

        if st.button("🔄 Reload data"):
            st.cache_data.clear()
            st.session_state["last_action"] = "reloaded"

    st.divider()
    st.subheader("🧩 Filters")

# =========================
# LOAD DATA
# =========================
if st.session_state["uploaded_mode"] and st.session_state["train_df"] is not None:
    train_df = st.session_state["train_df"]
    future_df = st.session_state["future_df"]
    cov_df = st.session_state["cov_df"]

    # model comparison
    m0 = st.session_state["train_model0"]
    m1 = st.session_state["train_model1"] if st.session_state["train_model1"] is not None else pd.DataFrame()
    m2 = st.session_state["train_model2"] if st.session_state["train_model2"] is not None else pd.DataFrame()
else:
    train_df, future_df, cov_df = load_outputs(st.session_state["output_dir"])
    m0, m1, m2 = load_comparison_models(st.session_state["output_dir"])

# =========================
# FILTER OPTIONS
# =========================
def _collect_opts():
    gen2_opts = ["ALL"]
    bu_opts = ["ALL"]
    mkt_opts = ["ALL"]
    q_opts = ["ALL"]

    for df in [train_df, future_df]:
        if df is None or df.empty:
            continue
        if "Gen2_Feature" in df.columns:
            gen2_opts += df["Gen2_Feature"].dropna().astype(str).unique().tolist()
        if "BU" in df.columns:
            bu_opts += df["BU"].dropna().astype(str).unique().tolist()
        if "Market" in df.columns:
            mkt_opts += df["Market"].dropna().astype(str).unique().tolist()
        if "Quarter" in df.columns:
            q_opts += df["Quarter"].dropna().astype(str).unique().tolist()

    gen2_opts = ["ALL"] + sorted(set(gen2_opts[1:]))
    bu_opts = ["ALL"] + sorted(set(bu_opts[1:]))
    mkt_opts = ["ALL"] + sorted(set(mkt_opts[1:]))
    q_opts = ["ALL"] + sorted(set(q_opts[1:]))

    return gen2_opts, bu_opts, mkt_opts, q_opts

gen2_opts, bu_opts, mkt_opts, q_opts = _collect_opts()

with st.sidebar:
    st.session_state["selected_gen2"] = st.selectbox("Gen2", gen2_opts, index=gen2_opts.index(st.session_state["selected_gen2"]) if st.session_state["selected_gen2"] in gen2_opts else 0)
    st.session_state["selected_bu"] = st.selectbox("BU", bu_opts, index=bu_opts.index(st.session_state["selected_bu"]) if st.session_state["selected_bu"] in bu_opts else 0)
    st.session_state["selected_market"] = st.selectbox("Market", mkt_opts, index=mkt_opts.index(st.session_state["selected_market"]) if st.session_state["selected_market"] in mkt_opts else 0)
    st.session_state["selected_quarter"] = st.selectbox("Quarter", q_opts, index=q_opts.index(st.session_state["selected_quarter"]) if st.session_state["selected_quarter"] in q_opts else 0)

    st.divider()
    st.subheader("🧪 Scenario")
    st.session_state["scenario_multiplier"] = st.slider("Forecast multiplier", 0.5, 1.5, float(st.session_state["scenario_multiplier"]), 0.05)

# filtered
f_train = filter_df(train_df, st.session_state["selected_gen2"], st.session_state["selected_bu"], st.session_state["selected_market"], st.session_state["selected_quarter"])
f_future = filter_df(future_df, st.session_state["selected_gen2"], st.session_state["selected_bu"], st.session_state["selected_market"], st.session_state["selected_quarter"])

# missing reasons
missing_reasons_df = detect_missing_gen2_reasons(cov_df, train_df, future_df)


# =========================
# KPI BLOCK
# =========================
def kpi_block(train_df: pd.DataFrame, future_df: pd.DataFrame, cov_df: pd.DataFrame):
    n_train = len(train_df) if train_df is not None else 0
    n_future = len(future_df) if future_df is not None else 0
    n_cov = len(cov_df) if cov_df is not None else 0

    missing_hist = None
    if cov_df is not None and not cov_df.empty and "in_historical" in cov_df.columns:
        missing_hist = int((~cov_df["in_historical"].astype(bool)).sum())

    # future <=0
    bad_future = 0
    if future_df is not None and not future_df.empty and "ML_FORECAST_QTY" in future_df.columns:
        bad_future = int(((pd.to_numeric(future_df["ML_FORECAST_QTY"], errors="coerce").fillna(0) <= 0)).sum())

    # holdout improvement (quick)
    holdout_msg = "N/A"
    if train_df is not None and not train_df.empty and "ACTUAL_QTY" in train_df.columns and "ML_PRED_TRAIN" in train_df.columns:
        tmp = train_df.copy()
        if "Quarter_index" in tmp.columns:
            tmp = tmp.sort_values("Quarter_index")
        else:
            tmp = tmp.reset_index(drop=True)
        split = int(len(tmp) * 0.8)
        val = tmp.iloc[split:].copy()

        if len(val) > 0:
            y = val["ACTUAL_QTY"].astype(float).values
            yhat = val["ML_PRED_TRAIN"].astype(float).values
            mae_h = float(np.mean(np.abs(y - yhat)))

            baseline_col = "BASELINE_SCALED" if "BASELINE_SCALED" in val.columns else ("fcst_last" if "fcst_last" in val.columns else None)
            if baseline_col:
                b = val[baseline_col].astype(float).values
                mae_b = float(np.mean(np.abs(y - b)))
                if mae_b > 0:
                    imp = (mae_b - mae_h) / mae_b * 100
                    holdout_msg = f"{imp:.1f}% MAE improvement"

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Train rows", f"{n_train:,}")
    c2.metric("Future rows", f"{n_future:,}")
    c3.metric("Coverage (Gen2)", f"{n_cov:,}")
    c4.metric("Missing Gen2 (Historical)", "—" if missing_hist is None else f"{missing_hist}")
    c5.metric("Future <=0", f"{bad_future}")

    c6, c7, c8, c9, c10 = st.columns(5)
    c6.metric("Holdout improvement", holdout_msg)
    if future_df is not None and not future_df.empty and "ML_FORECAST_QTY" in future_df.columns:
        total = float(pd.to_numeric(future_df["ML_FORECAST_QTY"], errors="coerce").fillna(0).sum())
        c7.metric("Total forecast", f"{total:,.0f}")
    else:
        c7.metric("Total forecast", "N/A")

    if train_df is not None and not train_df.empty and "ACTUAL_QTY" in train_df.columns:
        c8.metric("Avg actual (train)", f"{float(train_df['ACTUAL_QTY'].mean()):,.0f}")
    else:
        c8.metric("Avg actual (train)", "N/A")

    if train_df is not None and not train_df.empty and "ML_PRED_TRAIN" in train_df.columns:
        c9.metric("Avg hybrid pred (train)", f"{float(train_df['ML_PRED_TRAIN'].mean()):,.0f}")
    else:
        c9.metric("Avg hybrid pred (train)", "N/A")

    c10.metric("Dashboard mode", "Upload" if st.session_state["uploaded_mode"] else "Repo Folder")


# =========================
# HEADER
# =========================
hero(
    "📈 DemandPulse 360 — Quarterly Forecast Dashboard",
    "Hybrid Forecast (ML + Baseline), strict mapping enforcement, QA evidence, Model Comparison, and Share-ready reporting.",
)

# =========================
# TABS
# =========================
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🏠 Overview",
    "🔍 EDA",
    "⚙️ Prediction Engine",
    "📄 Report",
    "🧪 Model Comparison",
    "🚀 Share / Deploy",
])

# -------------------------
# TAB 1: OVERVIEW
# -------------------------
with tab1:
    section_title("Executive KPIs", "✨")
    kpi_block(train_df, future_df, cov_df)

    st.divider()
    c1, c2 = st.columns([1.2, 1.0], gap="large")

    with c1:
        section_title("Forecast Trend (Filtered)", "📊")
        fig = plot_forecast_trend(f_future, "Forecast Trend (Filtered)")

    with c2:
        section_title("Coverage + Missing Reason (Auto)", "🧭")
        if missing_reasons_df is None or missing_reasons_df.empty:
            st.info("Coverage report not found / empty.")
        else:
            st.dataframe(missing_reasons_df, use_container_width=True)

    st.divider()
    section_title("Downloads", "⬇️")
    d1, d2, d3 = st.columns(3)
    with d1:
        if train_df is not None and not train_df.empty:
            st.download_button(
                "Download train_df_with_ml_preds.csv",
                data=train_df.to_csv(index=False).encode("utf-8"),
                file_name="train_df_with_ml_preds.csv",
                mime="text/csv",
            )
    with d2:
        if future_df is not None and not future_df.empty:
            st.download_button(
                "Download ML_Quarterly_Forecast_Gen2.csv",
                data=future_df.to_csv(index=False).encode("utf-8"),
                file_name="ML_Quarterly_Forecast_Gen2.csv",
                mime="text/csv",
            )
    with d3:
        if cov_df is not None and not cov_df.empty:
            st.download_button(
                "Download coverage_report_gen2.csv",
                data=cov_df.to_csv(index=False).encode("utf-8"),
                file_name="coverage_report_gen2.csv",
                mime="text/csv",
            )

# -------------------------
# TAB 2: EDA
# -------------------------
with tab2:
    section_title("EDA (Train & Future)", "🔍")
    info_banner("Tip: Use filters on the left to focus on a Gen2/BU/Market/Quarter.", "violet")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        section_title("Train Stats", "📘")
        if train_df is None or train_df.empty:
            st.warning("Train file missing.")
        else:
            cols = [c for c in ["ACTUAL_QTY", "ML_PRED_TRAIN_RAW", "ML_PRED_TRAIN", "BASELINE_SCALED", "fcst_last", "fcst_mean"] if c in train_df.columns]
            if cols:
                st.dataframe(train_df[cols].describe().T, use_container_width=True)

            with st.expander("Worst Hybrid Errors (Top 25)"):
                if "ACTUAL_QTY" in train_df.columns and "ML_PRED_TRAIN" in train_df.columns:
                    tmp = train_df.copy()
                    tmp["abs_err"] = (tmp["ACTUAL_QTY"].astype(float) - tmp["ML_PRED_TRAIN"].astype(float)).abs()
                    show_cols = [c for c in ["Gen2_Feature", "BU", "Market", "Quarter", "ACTUAL_QTY", "ML_PRED_TRAIN", "abs_err"] if c in tmp.columns]
                    st.dataframe(tmp.sort_values("abs_err", ascending=False).head(25)[show_cols], use_container_width=True)

    with c2:
        section_title("Future Stats", "🟩")
        if future_df is None or future_df.empty:
            st.warning("Future file missing.")
        else:
            if "ML_FORECAST_QTY" in future_df.columns:
                st.dataframe(future_df[["ML_FORECAST_QTY"]].describe().T, use_container_width=True)
            if "FORECAST_SOURCE" in future_df.columns:
                with st.expander("Forecast Source Mix"):
                    vc = future_df["FORECAST_SOURCE"].value_counts().reset_index()
                    vc.columns = ["FORECAST_SOURCE", "count"]
                    st.dataframe(vc, use_container_width=True)

    st.divider()
    section_title("Filtered Preview + Download", "🧩")
    p1, p2 = st.columns(2, gap="large")
    with p1:
        st.write("Filtered Train")
        if f_train is None or f_train.empty:
            st.info("No rows for current filter.")
        else:
            st.dataframe(f_train.head(200), use_container_width=True)
            st.download_button(
                "Download filtered train (CSV)",
                data=f_train.to_csv(index=False).encode("utf-8"),
                file_name="filtered_train.csv",
                mime="text/csv",
            )
    with p2:
        st.write("Filtered Future")
        if f_future is None or f_future.empty:
            st.info("No rows for current filter.")
        else:
            st.dataframe(f_future.head(200), use_container_width=True)
            st.download_button(
                "Download filtered future (CSV)",
                data=f_future.to_csv(index=False).encode("utf-8"),
                file_name="filtered_future.csv",
                mime="text/csv",
            )

# -------------------------
# TAB 3: PREDICTION ENGINE
# -------------------------
with tab3:
    section_title("Prediction Engine (Interactive)", "⚙️")
    info_banner("Scenario slider lets the client simulate upsides/downsides without retraining.", "success")

    if future_df is None or future_df.empty:
        st.warning("Future forecast file missing.")
    else:
        left, right = st.columns([1.0, 1.2], gap="large")
        with left:
            section_title("Selected Context", "🎯")
            st.write("Gen2:", st.session_state["selected_gen2"])
            st.write("BU:", st.session_state["selected_bu"])
            st.write("Market:", st.session_state["selected_market"])
            st.write("Quarter:", st.session_state["selected_quarter"])
            st.write("Scenario multiplier:", st.session_state["scenario_multiplier"])

            if f_future is None or f_future.empty:
                st.info("No matching future rows for this selection.")
            else:
                tmp = f_future.copy()
                tmp["SCENARIO_FORECAST_QTY"] = tmp["ML_FORECAST_QTY"].astype(float) * float(st.session_state["scenario_multiplier"])
                tmp["SCENARIO_FORECAST_QTY"] = np.maximum(tmp["SCENARIO_FORECAST_QTY"].values, MIN_FORECAST_QTY)

                st.metric("Scenario total forecast", f"{float(tmp['SCENARIO_FORECAST_QTY'].sum()):,.0f}")

                st.download_button(
                    "Download scenario forecast (CSV)",
                    data=tmp.to_csv(index=False).encode("utf-8"),
                    file_name="scenario_forecast.csv",
                    mime="text/csv",
                )

        with right:
            section_title("Trend: Base vs Scenario", "📈")
            tmp = f_future.copy()
            if not tmp.empty and "ML_FORECAST_QTY" in tmp.columns:
                tmp["SCENARIO_FORECAST_QTY"] = tmp["ML_FORECAST_QTY"].astype(float) * float(st.session_state["scenario_multiplier"])
                tmp["SCENARIO_FORECAST_QTY"] = np.maximum(tmp["SCENARIO_FORECAST_QTY"].values, MIN_FORECAST_QTY)

                if "Quarter_index" in tmp.columns:
                    tmp = tmp.sort_values("Quarter_index")
                else:
                    tmp = tmp.sort_values("Quarter")

                fig = plt.figure()
                plt.plot(tmp["Quarter"].astype(str), tmp["ML_FORECAST_QTY"].astype(float), marker="o", label="Base")
                plt.plot(tmp["Quarter"].astype(str), tmp["SCENARIO_FORECAST_QTY"].astype(float), marker="o", label="Scenario")
                plt.xticks(rotation=45, ha="right")
                plt.title("Forecast Comparison")
                plt.ylabel("Qty")
                plt.legend()
                plt.tight_layout()
                st.pyplot(fig)

            with st.expander("Show matching future rows"):
                st.dataframe(f_future, use_container_width=True)

# -------------------------
# TAB 4: REPORT (PDF)
# -------------------------
with tab4:
    section_title("Report Generator (PDF)", "📄")
    info_banner("Generate a shareable PDF summary for non-technical stakeholders.", "info")

    if future_df is None or future_df.empty:
        st.warning("Future file missing.")
    else:
        c1, c2 = st.columns([1.0, 1.2], gap="large")

        with c1:
            report_title = st.text_input("Report title", value="DemandPulse 360 — Forecast Report")
            include_filtered = st.toggle("Use current filters", value=True)
            top_n = st.slider("Rows in snapshot table", 5, 50, 18)
            if st.button("📄 Build PDF Report"):
                st.session_state["last_action"] = "build_pdf"

        with c2:
            rep_future = f_future if include_filtered else future_df.copy()
            rep_train = f_train if include_filtered else train_df.copy()

            kpis = {
                "Gen2 filter": st.session_state["selected_gen2"] if include_filtered else "ALL",
                "BU filter": st.session_state["selected_bu"] if include_filtered else "ALL",
                "Market filter": st.session_state["selected_market"] if include_filtered else "ALL",
                "Quarter filter": st.session_state["selected_quarter"] if include_filtered else "ALL",
                "Rows (future)": len(rep_future),
                "Rows (train)": 0 if rep_train is None else len(rep_train),
                "Scenario multiplier": st.session_state["scenario_multiplier"],
            }

            fig_png = None
            fig = plot_forecast_trend(rep_future, "Forecast Trend (Report)")
            if fig is not None:
                fig_png = fig_to_png_bytes(fig)

            snapshot = rep_future.head(top_n) if rep_future is not None else pd.DataFrame()
            if snapshot is not None and not snapshot.empty:
                st.dataframe(snapshot, use_container_width=True)

            if st.session_state["last_action"] == "build_pdf":
                pdf_bytes = make_pdf_report(kpis=kpis, fig_png=fig_png, table_df=snapshot, title=report_title)
                st.download_button(
                    "⬇️ Download PDF report",
                    data=pdf_bytes,
                    file_name="DemandPulse360_Report.pdf",
                    mime="application/pdf",
                )
                st.success("PDF ready.")

# -------------------------
# TAB 5: MODEL COMPARISON
# -------------------------
with tab5:
    section_title("Model Comparison (Baseline vs Model0 vs Model1 vs Model2)", "🧪")
    info_banner(
        "Comparison is time-holdout based. Model1/Model2 auto-detect if files exist (or upload them). "
        "Best practice: keep output schema consistent across models.",
        "violet"
    )

    def eval_model(train_df_local: pd.DataFrame, label: str):
        if train_df_local is None or train_df_local.empty:
            return None

        needed = ["ACTUAL_QTY"]
        if not all(c in train_df_local.columns for c in needed):
            return None

        tmp = train_df_local.copy()
        if "Quarter_index" in tmp.columns:
            tmp = tmp.sort_values("Quarter_index")
        else:
            tmp = tmp.reset_index(drop=True)

        split = int(len(tmp) * 0.8)
        val = tmp.iloc[split:].copy()
        if len(val) == 0:
            return None

        y = val["ACTUAL_QTY"].astype(float).values

        # baseline
        baseline_col = "BASELINE_SCALED" if "BASELINE_SCALED" in val.columns else ("fcst_last" if "fcst_last" in val.columns else None)
        b_mae = b_smape = b_mape = None
        if baseline_col:
            b = val[baseline_col].astype(float).values
            b_mae = float(np.mean(np.abs(y - b)))
            b_smape = smape(y, b)
            b_mape = mape_safe(y, b)

        # model pred
        pred_col = "ML_PRED_TRAIN" if "ML_PRED_TRAIN" in val.columns else None
        m_mae = m_smape = m_mape = None
        if pred_col:
            p = val[pred_col].astype(float).values
            m_mae = float(np.mean(np.abs(y - p)))
            m_smape = smape(y, p)
            m_mape = mape_safe(y, p)

        return {
            "model": label,
            "n_val": len(val),
            "baseline_MAE": b_mae,
            "baseline_sMAPE": b_smape,
            "baseline_MAPE": b_mape,
            "model_MAE": m_mae,
            "model_sMAPE": m_smape,
            "model_MAPE": m_mape,
            "MAE_improvement_%": (None if (b_mae is None or m_mae is None or b_mae == 0) else (b_mae - m_mae) / b_mae * 100),
        }

    rows = []
    r0 = eval_model(m0, "Model0 (Current)")
    if r0: rows.append(r0)
    r1 = eval_model(m1, "Model1")
    if r1: rows.append(r1)
    r2 = eval_model(m2, "Model2")
    if r2: rows.append(r2)

    if not rows:
        st.warning("No model comparison files found. Add model1/model2 train outputs or upload them.")
    else:
        comp = pd.DataFrame(rows)
        # nicer formatting
        show_cols = ["model", "n_val", "baseline_MAE", "model_MAE", "MAE_improvement_%", "baseline_sMAPE", "model_sMAPE", "baseline_MAPE", "model_MAPE"]
        comp = comp[show_cols]
        st.dataframe(comp, use_container_width=True)

        # highlight best
        if "model_MAE" in comp.columns:
            best = comp.sort_values("model_MAE", ascending=True).head(1)
            if len(best) == 1:
                info_banner(f"🏆 Best (lowest MAE): <b>{best.iloc[0]['model']}</b> with MAE={best.iloc[0]['model_MAE']:.0f}", "success")

# -------------------------
# TAB 6: SHARE / DEPLOY
# -------------------------
with tab6:
    section_title("How to Share the Dashboard (Streamlit Cloud + others)", "🚀")

    info_banner(
        "Goal: share with users who don't know code. The best option is **Streamlit Cloud** or an internal server.",
        "success"
    )

    st.markdown("### ✅ Option A: Streamlit Cloud (Recommended)")
    st.markdown(
        """
        **Steps:**
        1) Create a GitHub repo (client can do this if they have access).  
        2) Put these in the repo:
           - `app.py`
           - `requirements.txt`
           - `data/outputs/` (or provide upload mode; better for privacy)
           - `.streamlit/config.toml` (theme)
           - `README.md`
        3) Go to Streamlit Cloud → New App → connect repo → choose `app.py`
        4) Deploy → share the link to non-technical users ✅

        **Best practice:** avoid committing sensitive data. Use upload mode or store outputs in a private cloud bucket.
        """
    )

    st.markdown("### ✅ requirements.txt (example)")
    st.code(
        "\n".join([
            "streamlit",
            "pandas",
            "numpy",
            "matplotlib",
            "reportlab",
        ]),
        language="text"
    )

    st.markdown("### ✅ Theme config (recommended)")
    st.code(
        """[theme]
primaryColor="#4F46E5"
backgroundColor="#F7F8FC"
secondaryBackgroundColor="#FFFFFF"
textColor="#111827"
font="sans serif"
""",
        language="toml"
    )

    st.markdown("### Option B: Local share (non-code users)")
    st.markdown(
        """
        - Run on a shared machine/server: `streamlit run app.py --server.port 8501 --server.address 0.0.0.0`
        - Everyone opens: `http://<server-ip>:8501`
        """
    )

    st.markdown("### Option C: Package as EXE (Windows)")
    st.markdown(
        """
        - Use PyInstaller to bundle app + dependencies (advanced)
        - Still needs local environment sometimes; Cloud is easier.
        """
    )

    st.divider()
    section_title("Deployment Checklist", "✅")
    st.markdown(
        """
        - [ ] Repo structure clean  
        - [ ] requirements.txt present  
        - [ ] `.streamlit/config.toml` present  
        - [ ] Data privacy plan (upload mode or private repo)  
        - [ ] README has step-by-step run + deploy instructions  
        """
    )

# =========================
# FOOTER
# =========================
with st.expander("ℹ️ Notes", expanded=False):
    st.write(
        """
        - This app uses caching for faster load.
        - Filters + scenario are stored in Session State.
        - Missing Gen2 reasons are auto-inferred from coverage + train/future presence.
        - Model Comparison supports Model0 + optional Model1/Model2 files.
        """
    )
