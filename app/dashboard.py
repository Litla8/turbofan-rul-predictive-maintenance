"""Streamlit asset-monitoring dashboard.

Run (from the project root):
    streamlit run app/dashboard.py

Data: by default the NASA test fleet (engines still in service, histories cut before failure).
You can upload your own file in the same 26-column NASA format.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.config import load_config
from src.ingestion import read_cmapss_file, read_rul_file
from src.monitoring import drift_report, log_event
from src.scoring import InputValidationError, Scorer

st.set_page_config(page_title="Turbofan fleet health", layout="wide")
TIER_COLORS = {"Critical": "#dc3c3d", "High": "#f18a59", "Medium": "#fbb315", "Low": "#0aac23"}
TIER_ORDER = ["Critical", "High", "Medium", "Low"]
SENSOR_NAMES = {"s2": "T24 LPC outlet temp", "s3": "T30 HPC outlet temp", "s4": "T50 LPT outlet temp",
                "s7": "P30 HPC outlet pressure", "s8": "Nf fan speed", "s9": "Nc core speed",
                "s11": "Ps30 HPC static pressure", "s12": "phi fuel flow ratio", "s13": "NRf corrected fan speed",
                "s14": "NRc corrected core speed", "s15": "BPR bypass ratio", "s17": "htBleed bleed enthalpy",
                "s20": "W31 HPT coolant bleed", "s21": "W32 LPT coolant bleed"}
CFG = load_config()

# Streamlit Community Cloud: raw data and models/ are git-ignored, so fall back to the small
# demo bundle committed in demo/ (created with `python -m src.make_demo_bundle FD001`).
DEMO = ROOT / "demo"
if not (CFG["paths"]["models_dir"] / "reference_FD001.json").exists() and (DEMO / "models").exists():
    CFG["paths"]["models_dir"] = DEMO / "models"
if not (CFG["paths"]["raw_dir"] / "test_FD001.txt").exists() and (DEMO / "data").exists():
    CFG["paths"]["raw_dir"] = DEMO / "data"
USING_DEMO = str(CFG["paths"]["models_dir"]).startswith(str(DEMO))


@st.cache_resource
def get_scorer(subset):
    return Scorer.load(subset, CFG)


@st.cache_data(show_spinner="Scoring fleet...")
def score_fleet(subset):
    raw = read_cmapss_file(CFG["paths"]["raw_dir"] / f"test_{subset}.txt")
    latest, hist = get_scorer(subset).score(raw)
    return raw, latest, hist


# ---------------- sidebar ----------------
st.sidebar.title("Turbofan fleet health")
subset = st.sidebar.selectbox("Dataset / model", [s for s in ("FD001", "FD002", "FD003", "FD004")
                                                  if (CFG["paths"]["models_dir"] / f"reference_{s}.json").exists()] or ["FD001"])
upload = st.sidebar.file_uploader("Upload readings (NASA 26-column .txt)", type=["txt", "csv"])
st.sidebar.caption("Default fleet: NASA test engines (histories cut before failure).")
if USING_DEMO:
    st.sidebar.caption("Running from the bundled demo artifacts (demo/).")
st.sidebar.markdown("[Source code & docs](https://github.com/Litla8/turbofan-rul-predictive-maintenance)")

try:
    scorer = get_scorer(subset)
except FileNotFoundError as e:
    st.error(f"Model artifacts missing: {e}")
    st.stop()

# read_cmapss_file needs a path; write uploads to a temp file
raw_bytes = None
if upload is not None:
    raw_bytes = upload.getvalue()
try:
    if raw_bytes:
        import tempfile
        tmp = Path(tempfile.gettempdir()) / "turbofan_upload.txt"; tmp.write_bytes(raw_bytes)
        raw = read_cmapss_file(tmp); latest, hist = scorer.score(raw)
    else:
        raw, latest, hist = score_fleet(subset)
except InputValidationError as e:
    st.error("Input rejected: " + "; ".join(e.report["errors"]))
    st.stop()
except ValueError as e:
    st.error(f"Could not read file: {e}")
    st.stop()

truth = None
rul_path = CFG["paths"]["raw_dir"] / f"RUL_{subset}.txt"
if raw_bytes is None and rul_path.exists():
    truth = read_rul_file(rul_path).set_index("unit")["rul_true"]

tab1, tab2, tab3, tab4 = st.tabs(["Fleet overview", "Engine detail", "Maintenance queue", "Model health"])

# ---------------- fleet overview ----------------
with tab1:
    counts = latest.tier_name.value_counts().reindex(TIER_ORDER, fill_value=0)
    c = st.columns(6)
    c[0].metric("Engines", len(latest))
    for i, t in enumerate(TIER_ORDER):
        c[i + 1].metric(t, int(counts[t]))
    c[5].metric("Avg predicted RUL", f"{latest.pred_smooth.mean():.0f} cycles")

    left, right = st.columns([2, 1])
    with left:
        st.subheader("Predicted RUL per engine")
        chart = alt.Chart(latest).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("unit:O", title="engine", sort=alt.EncodingSortField("pred_smooth")),
            y=alt.Y("pred_smooth:Q", title="predicted RUL (cycles, smoothed)"),
            color=alt.Color("tier_name:N", scale=alt.Scale(domain=TIER_ORDER, range=[TIER_COLORS[t] for t in TIER_ORDER]), title="tier"),
            tooltip=["unit", "cycle", alt.Tooltip("pred_smooth:Q", format=".0f", title="pred RUL"), "tier_name",
                     alt.Tooltip("fail_prob:Q", format=".2f", title="P(fail ≤30)")]).properties(height=320)
        st.altair_chart(chart, width="stretch")
    with right:
        st.subheader("Recent alerts")
        alerts = latest[(latest.tier <= 1) | latest.anomaly_alarm].sort_values("pred_smooth")
        if alerts.empty:
            st.success("No engines in Critical/High tier and no anomaly alarms.")
        for r in alerts.head(10).itertuples():
            st.markdown(f"**Engine {r.unit}** · {r.tier_name} · {r.pred_smooth:.0f} cycles"
                        + (" · anomaly alarm" if r.anomaly_alarm else ""))

# ---------------- engine detail ----------------
with tab2:
    unit = st.selectbox("Engine", latest.sort_values("pred_smooth").unit.tolist())
    row = latest[latest.unit == unit].iloc[0]
    c = st.columns(5)
    c[0].metric("Predicted RUL", f"{row.pred_smooth:.0f} cycles")
    c[1].metric("Risk tier", row.tier_name)
    c[2].metric("P(fail within 30)", f"{row.fail_prob:.0%}")
    c[3].metric("Anomaly", "ALARM" if row.anomaly_alarm else "normal")
    c[4].metric("True RUL (test data)", f"{int(truth[unit])}" if truth is not None else "n/a")
    st.info(row.recommendation)
    st.caption("Typical error of the model for engines near failure (true RUL ≤ 30): about ±4 cycles (RMSE 3.5); "
               "for engines far from failure: about ±15 cycles. See docs/04_models.md.")

    h = hist[hist.unit == unit]
    band = h.assign(lo=(h.pred_smooth - np.where(h.pred_smooth <= 30, 4, 15)).clip(lower=0),
                    hi=h.pred_smooth + np.where(h.pred_smooth <= 30, 4, 15))
    base = alt.Chart(band).encode(x=alt.X("cycle:Q", title="cycle"))
    rul_chart = (base.mark_area(opacity=0.15, color="#257de0").encode(y="lo:Q", y2="hi:Q")
                 + base.mark_line(color="#b0b0b0").encode(y=alt.Y("pred:Q", title="predicted RUL (cycles)"))
                 + base.mark_line(color="#257de0", strokeWidth=2).encode(y="pred_smooth:Q",
                    tooltip=["cycle", alt.Tooltip("pred_smooth:Q", format=".0f"), "tier_name"])).properties(height=260,
                    title="Predicted RUL over time (gray raw, blue smoothed, band = typical error)")
    left, right = st.columns([3, 2])
    left.altair_chart(rul_chart, width="stretch")
    if isinstance(row.get("top_drivers"), list):
        d = pd.DataFrame(row.top_drivers)
        d["effect"] = np.where(d.contribution_cycles < 0, "lowers RUL (worn)", "raises RUL (healthy)")
        bar = alt.Chart(d).mark_bar().encode(
            y=alt.Y("feature:N", sort=None, title=None), x=alt.X("contribution_cycles:Q", title="contribution (cycles)"),
            color=alt.Color("effect:N", scale=alt.Scale(domain=["lowers RUL (worn)", "raises RUL (healthy)"], range=["#f47230", "#257de0"])),
            tooltip=["feature", "contribution_cycles"]).properties(height=260, title="Top drivers of this prediction (SHAP)")
        right.altair_chart(bar, width="stretch")
        right.caption("SHAP shows association with the prediction, not physical cause.")

    sensors = st.multiselect("Sensor trends", scorer.pipe.sensors_, default=["s11", "s4", "s15"],
                             format_func=lambda s: f"{s} · {SENSOR_NAMES.get(s, '')}")
    if sensors:
        r = raw[raw.unit == unit].melt(id_vars=["cycle"], value_vars=sensors, var_name="sensor")
        r["smooth"] = r.groupby("sensor")["value"].transform(lambda s: s.rolling(10, min_periods=1).mean())
        st.altair_chart(alt.Chart(r).mark_line().encode(x="cycle:Q", y=alt.Y("smooth:Q", scale=alt.Scale(zero=False), title="10-cycle mean"),
                        color="sensor:N").properties(height=200).facet(column="sensor:N").resolve_scale(y="independent"))

# ---------------- maintenance queue ----------------
with tab3:
    st.subheader("Ranked maintenance queue")
    lead = CFG["decision"]["maintenance_lead_time_cycles"]
    q = latest.sort_values(["tier", "pred_smooth"]).copy()
    win = (q.pred_smooth - lead).clip(lower=0).round().astype(int)
    q["inspection window"] = np.where(q.tier == 0, "now", win.astype(str) + np.where(win == 1, " cycle", " cycles"))
    q["main driver"] = [d[0]["feature"] if isinstance(d, list) and d else "" for d in q.get("top_drivers", [[]] * len(q))]
    q["status"] = "open"
    show = q[["unit", "tier_name", "pred_smooth", "fail_prob", "anomaly_alarm", "inspection window", "main driver", "recommendation", "status"]]
    show = show.rename(columns={"unit": "engine", "tier_name": "tier", "pred_smooth": "pred RUL", "fail_prob": "P(fail ≤30)", "anomaly_alarm": "anomaly"})
    only_action = st.toggle("Show only Critical / High / Medium", value=True)
    if only_action:
        show = show[show.tier.isin(["Critical", "High", "Medium"])]
    edited = st.data_editor(show.round({"pred RUL": 0, "P(fail ≤30)": 2}), hide_index=True, width="stretch",
                            column_config={"status": st.column_config.SelectboxColumn(options=["open", "scheduled", "done"])},
                            disabled=[c for c in show.columns if c != "status"])
    st.download_button("Download queue (CSV)", edited.to_csv(index=False), "maintenance_queue.csv", "text/csv")
    st.caption(f"Policy: schedule maintenance when smoothed predicted RUL ≤ {CFG['decision'].get('policy_trigger_rul', 30)} cycles "
               f"(lead time {lead} cycles). Thresholds are configurable in configs/config.yaml.")

# ---------------- model health ----------------
with tab4:
    st.subheader("Model health")
    c = st.columns(3)
    c[0].metric("Model version", scorer.model_version)
    c[1].metric("Features", len(scorer.reg["features"]))
    m_path = CFG["paths"]["reports_dir"] / "metrics" / f"models_{subset}.json"
    if m_path.exists():
        m = json.loads(m_path.read_text())["final_lightgbm_all_engines"]["test_official"]
        c[2].metric("Test RMSE (offline evaluation)", f"{m['rmse']:.1f} cycles")
    if truth is not None:
        live = latest.set_index("unit").join(truth)
        rmse = float(np.sqrt(np.mean((live.pred - live.rul_true) ** 2)))
        st.write(f"**Delayed-outcome check:** on this fleet, RMSE vs true RUL = **{rmse:.1f} cycles** "
                 f"(in production this is computed once true failure times become known).")

    st.markdown("**Data quality** (input validation)")
    warns = latest.attrs.get("warnings", [])
    if not warns:
        st.success("All checks passed: schema, missing values, duplicates, ranges.")
    for w in warns:
        st.warning(w)

    st.markdown("**Drift vs training data**: Population Stability Index on each engine's first 30 cycles "
                "(< 0.1 stable, 0.1 to 0.25 moderate, > 0.25 major)")
    drift = drift_report(raw, scorer.reference, scorer.pipe.sensors_)
    st.dataframe(drift, hide_index=True, width="stretch")
    st.caption("Early-life readings are compared so that normal wear late in life is not mistaken for drift. "
               "Major drift on one sensor → check that sensor; on three or more → retraining review (docs/06_monitoring_plan.md).")

    st.markdown("**Prediction distribution** (this fleet vs training reference)")
    ref_q = scorer.reference.get("prediction_quantiles")
    st.write(pd.DataFrame({"quantile": ["10%", "25%", "50%", "75%", "90%"],
                           "this fleet": np.quantile(latest.pred, [0.1, 0.25, 0.5, 0.75, 0.9]).round(1),
                           "training": np.round(ref_q, 1) if ref_q else None}))
    log_event(CFG["paths"]["reports_dir"] / "monitoring" / "dashboard_log.jsonl",
              {"event": "dashboard_score", "subset": subset, "n_engines": len(latest), "mean_pred": float(latest.pred.mean()),
               "max_psi": float(drift.psi.max()) if len(drift) else None, "tiers": latest.tier_name.value_counts().to_dict()})
