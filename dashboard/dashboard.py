"""
dashboard.py — ISO-NE Energy Demand Forecast
Optimized for 13-inch display (HP Envy, ~1920x1080)
"""

import streamlit as st
import pandas as pd
import numpy as np
import psycopg2
import requests
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(
    page_title="ISO-NE Forecast",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Compact CSS for 13" screen ─────────────────────────────────────────────────
st.markdown("""
<style>
/* Tighten default Streamlit padding for small screens */
.main .block-container { padding: 0.5rem 1rem 1rem 1rem; max-width: 100%; }
[data-testid="stMetric"] { background: #1e2130; border-radius: 8px; padding: 10px 14px; }
[data-testid="stMetricLabel"] { font-size: 11px !important; }
[data-testid="stMetricValue"] { font-size: 20px !important; }
[data-testid="stMetricDelta"] { font-size: 11px !important; }
div[data-testid="stTabs"] button { font-size: 13px; padding: 4px 12px; }
.stDataFrame { font-size: 12px; }
h1 { font-size: 18px !important; margin-bottom: 0.25rem !important; }
h2 { font-size: 15px !important; }
h3 { font-size: 13px !important; }
/* Tag pills */
.tag { background:#2a2d3e; border-radius:4px; padding:2px 7px;
       font-size:11px; color:#9e9e9e; display:inline-block; margin-right:4px; }
/* Status badges */
.badge-ok  { background:#1b3a1b; color:#4CAF50; border-radius:4px; padding:2px 8px; font-size:11px; }
.badge-err { background:#3a1b1b; color:#f44336; border-radius:4px; padding:2px 8px; font-size:11px; }
.badge-run { background:#1b2a3a; color:#2196F3; border-radius:4px; padding:2px 8px; font-size:11px; }
.badge-neu { background:#2a2a2a; color:#9e9e9e; border-radius:4px; padding:2px 8px; font-size:11px; }
/* Task bar */
.task-row { display:flex; align-items:center; gap:6px; margin:4px 0; font-size:12px; }
.task-name { flex:1; color:#ccc; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.task-bar-bg { flex:2; height:4px; background:#2a2d3e; border-radius:2px; }
.task-bar-fill { height:4px; border-radius:2px; }
.task-dur { font-size:11px; color:#666; min-width:30px; text-align:right; }
/* Log box */
.log-box { background:#0d1117; border-radius:6px; padding:10px; font-family:monospace;
           font-size:11px; color:#8b949e; height:180px; overflow-y:auto; white-space:pre-wrap; }
</style>
""", unsafe_allow_html=True)

# ── Config ─────────────────────────────────────────────────────────────────────
DB_CONFIG = {
    "host":     os.getenv("DB_HOST",     "172.20.16.1"),
    "port":     int(os.getenv("DB_PORT", "5432")),
    "dbname":   os.getenv("DB_NAME",     "energy_forecast"),
    "user":     os.getenv("DB_USER",     "postgres"),
    "password": os.getenv("DB_PASSWORD", "postgres"),
}
AIRFLOW_BASE = os.getenv("AIRFLOW_BASE", "http://localhost:8080")
AIRFLOW_USER = os.getenv("AIRFLOW_USER", "admin")
AIRFLOW_PASS = os.getenv("AIRFLOW_PASS", "t2X5mrXcxPA2EMxk")
MODEL_DIR    = Path(os.getenv("MODEL_DIR", "/home/hp_envy/demand_hourly/models"))

# ── Helpers ────────────────────────────────────────────────────────────────────
def db_query(sql, params=None):
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        df   = pd.read_sql(sql, conn, params=params)
        conn.close()
        return df
    except Exception as e:
        st.error(f"DB: {e}")
        return pd.DataFrame()

@st.cache_data(ttl=82800)
def get_airflow_token():
    try:
        r = requests.post(f"{AIRFLOW_BASE}/auth/token",
                          json={"username": AIRFLOW_USER, "password": AIRFLOW_PASS},
                          timeout=5)
        if r.status_code == 200:
            return r.json().get("access_token")
    except Exception:
        pass
    return None

def af_get(path):
    try:
        t = get_airflow_token()
        if not t: return None
        r = requests.get(f"{AIRFLOW_BASE}/api/v2/{path}",
                         headers={"Authorization": f"Bearer {t}"}, timeout=5)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None

def af_post(path, payload=None):
    try:
        t = get_airflow_token()
        if not t: return 500, {"error": "no token"}
        r = requests.post(f"{AIRFLOW_BASE}/api/v2/{path}",
                          headers={"Authorization": f"Bearer {t}"},
                          json=payload or {}, timeout=10)
        return r.status_code, r.json()
    except Exception as e:
        return 500, {"error": str(e)}

def fmt_dur(start, end):
    if not start or not end or str(end) in ("None","nan"):
        return "—"
    try:
        s = (pd.Timestamp(end) - pd.Timestamp(start)).total_seconds()
        if s < 60:  return f"{int(s)}s"
        if s < 3600: return f"{int(s//60)}m{int(s%60):02d}s"
        return f"{int(s//3600)}h{int((s%3600)//60):02d}m"
    except Exception:
        return "—"

def state_badge(state):
    m = {"success":"badge-ok ✓","failed":"badge-err ✗",
         "running":"badge-run ▶","queued":"badge-neu ⏳"}
    cls, label = m.get(state, ("badge-neu","—")).split(" ", 1)
    return f'<span class="{cls}">{label}</span>'

def task_color(state):
    return {"success":"#4CAF50","failed":"#f44336","running":"#2196F3",
            "skipped":"#666","upstream_failed":"#FF9800"}.get(state,"#555")

PLOT_LAYOUT = dict(
    template="plotly_dark", margin=dict(l=0,r=0,t=28,b=0),
    height=220, font=dict(size=11),
    legend=dict(orientation="h", yanchor="bottom", y=1.02,
                font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
)

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("## ⚡ ISO-NE Energy Forecast")
st.markdown(
    '<span class="tag">xgb_v4</span>'
    '<span class="tag">64 features</span>'
    '<span class="tag">solar position</span>'
    '<span class="tag">6h-ahead</span>',
    unsafe_allow_html=True,
)
st.markdown("")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "⚡ Live", "📈 History", "🧠 Model", "🔄 Airflow", "📋 Logs"
])

# ══════════════════════════════════════════════════════════════════════
# TAB 1 — LIVE FORECAST
# ══════════════════════════════════════════════════════════════════════
with tab1:
    df = db_query("""
        SELECT target_dt, prediction_mw, actual_demand, error_mw,
               abs_error_mw, pct_error, model_id, predicted_at
        FROM latest_predictions
        ORDER BY target_dt DESC LIMIT 300
    """)

    if df.empty:
        st.warning("No predictions in DB yet.")
    else:
        df["target_dt"]   = pd.to_datetime(df["target_dt"], utc=True)
        df["predicted_at"] = pd.to_datetime(df["predicted_at"], utc=True)
        latest = df.iloc[0]

        df_eval = df[df["abs_error_mw"].notna()].head(168)
        mae7 = df_eval["abs_error_mw"].mean() if not df_eval.empty else None
        df28  = df[df["abs_error_mw"].notna()].head(28*24)
        mape28 = df28["pct_error"].abs().mean() if not df28.empty else None

        c1,c2,c3,c4,c5 = st.columns(5)
        c1.metric("Next 6h forecast",
                  f"{latest['prediction_mw']:,.0f} MW")
        c2.metric("Target time",
                  latest["target_dt"].strftime("%b %d %H:%M UTC"))
        c3.metric("7-day MAE",
                  f"{mae7:,.0f} MW" if mae7 else "—",
                  delta=f"{'↑' if mae7 and mae7>712 else '↓'} vs 712 V4 baseline")
        c4.metric("28-day MAPE",
                  f"{mape28:.2f}%" if mape28 else "—")
        c5.metric("Active model", latest.get("model_id","xgb_v4"))

        st.markdown("---")
        df48 = df[df["target_dt"] >= df["target_dt"].max()-pd.Timedelta(hours=48)
                  ].sort_values("target_dt")

        fig = make_subplots(rows=2,cols=1,row_heights=[0.7,0.3],
                            shared_xaxes=True,vertical_spacing=0.04)
        act = df48[df48["actual_demand"].notna()]
        if not act.empty:
            fig.add_trace(go.Scatter(x=act["target_dt"],y=act["actual_demand"],
                name="✅ Actual",line=dict(color="#4CAF50",width=1.5)),row=1,col=1)
        fig.add_trace(go.Scatter(x=df48["target_dt"],y=df48["prediction_mw"],
            name="🔴 Predicted",line=dict(color="#f44336",width=1.5,dash="dash"),
            opacity=0.85),row=1,col=1)
        if not act.empty:
            fig.add_trace(go.Bar(x=act["target_dt"],y=act["error_mw"],
                name="Error",marker_color="#FF9800",opacity=0.6),row=2,col=1)
            fig.add_hline(y=0,line_color="white",line_width=0.5,row=2,col=1)
        fig.update_layout(**PLOT_LAYOUT, title="48h predicted vs actual")
        fig.update_yaxes(title_text="MW",row=1,col=1)
        fig.update_yaxes(title_text="Err",row=2,col=1)
        st.plotly_chart(fig,use_container_width=True)

        st.markdown("#### Recent predictions")
        disp = df.head(20)[["target_dt","prediction_mw","actual_demand",
                             "error_mw","pct_error","model_id"]].copy()
        disp["target_dt"] = disp["target_dt"].dt.strftime("%m-%d %H:%M")
        for c in ["prediction_mw","actual_demand","error_mw"]:
            disp[c] = disp[c].apply(lambda x: f"{x:,.0f}" if pd.notna(x) else "—")
        disp["pct_error"] = disp["pct_error"].apply(
            lambda x: f"{abs(x):.2f}%" if pd.notna(x) else "—")
        disp.columns = ["Target","Pred (MW)","Actual (MW)","Error (MW)","MAPE","Model"]
        st.dataframe(disp,use_container_width=True,hide_index=True,
                     height=280)

# ══════════════════════════════════════════════════════════════════════
# TAB 2 — 30-DAY HISTORY
# ══════════════════════════════════════════════════════════════════════
with tab2:
    df_h = db_query("""
        SELECT target_dt, prediction_mw, actual_demand,
               error_mw, abs_error_mw, pct_error
        FROM latest_predictions
        WHERE actual_demand IS NOT NULL
          AND predicted_at < target_dt
          AND target_dt >= NOW() - INTERVAL '30 days'
        ORDER BY target_dt
    """)

    if df_h.empty:
        st.info("Accumulating live predictions — check back after a few days.")
    else:
        df_h["target_dt"] = pd.to_datetime(df_h["target_dt"], utc=True)
        df_h["hour_et"]   = df_h["target_dt"].dt.tz_convert(
            "America/New_York").dt.hour

        mae   = df_h["abs_error_mw"].mean()
        rmse  = np.sqrt((df_h["error_mw"]**2).mean())
        mape  = df_h["pct_error"].abs().mean()
        bias  = df_h["error_mw"].mean()

        c1,c2,c3,c4 = st.columns(4)
        c1.metric("MAE",  f"{mae:,.0f} MW",  delta="vs V4 Aug 535 MW")
        c2.metric("RMSE", f"{rmse:,.0f} MW", delta="vs V4 Aug 712 MW")
        c3.metric("MAPE", f"{mape:.2f}%",    delta="vs V4 Aug 3.97%")
        c4.metric("Bias", f"{bias:+,.0f} MW")

        st.markdown("---")

        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=df_h["target_dt"],y=df_h["actual_demand"],
            name="✅ Actual",line=dict(color="#4CAF50",width=1.2)))
        fig2.add_trace(go.Scatter(x=df_h["target_dt"],y=df_h["prediction_mw"],
            name="🔴 Predicted",line=dict(color="#f44336",width=1.2,dash="dash"),
            opacity=0.8))
        fig2.update_layout(**PLOT_LAYOUT,title="30-day actual vs predicted (true 6h-ahead)")
        fig2.update_yaxes(title_text="MW")
        st.plotly_chart(fig2,use_container_width=True)

        col1,col2 = st.columns(2)
        with col1:
            mae_h = df_h.groupby("hour_et")["abs_error_mw"].mean().reset_index()
            colors = ["#f44336" if v>700 else "#FF9800" if v>500 else "#4CAF50"
                      for v in mae_h["abs_error_mw"]]
            fig3 = go.Figure(go.Bar(x=mae_h["hour_et"],y=mae_h["abs_error_mw"],
                marker_color=colors,opacity=0.85))
            fig3.update_layout(**PLOT_LAYOUT,title="MAE by hour ET")
            fig3.update_xaxes(tickvals=list(range(0,24,3)),
                ticktext=["12am","3am","6am","9am","12pm","3pm","6pm","9pm"])
            st.plotly_chart(fig3,use_container_width=True)

        with col2:
            fig4 = go.Figure(go.Histogram(x=df_h["error_mw"],nbinsx=50,
                marker_color="#f44336",opacity=0.7))
            fig4.add_vline(x=0,line_color="white",line_width=1)
            fig4.add_vline(x=bias,line_color="#FF9800",line_dash="dash",
                annotation_text=f"bias {bias:+.0f}")
            fig4.update_layout(**PLOT_LAYOUT,title="Error distribution")
            st.plotly_chart(fig4,use_container_width=True)

        csv = df_h[["target_dt","prediction_mw","actual_demand",
                    "error_mw","abs_error_mw","pct_error"]].to_csv(index=False)
        st.download_button("⬇ Download CSV", csv,
                           file_name="isone_30d.csv", mime="text/csv")

# ══════════════════════════════════════════════════════════════════════
# TAB 3 — MODEL INFO
# ══════════════════════════════════════════════════════════════════════
with tab3:
    meta_path = MODEL_DIR / "xgb_v4" / "metadata.json"
    meta = {}
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)

    c1,c2 = st.columns([1,2])
    with c1:
        st.markdown("#### Active model — xgb_v4")
        tbl = {
            "Target":       meta.get("target","LoadMw_T+6h"),
            "Features":     str(meta.get("n_features",64)),
            "Boost rounds": str(meta.get("best_round","249")),
            "Train rows":   f"{meta.get('train_rows',19657):,}",
            "Train end":    meta.get("train_end","2026-04-30"),
            "Weather":      "hist forecast API",
            "Solar":        "elevation + proxy",
        }
        for k,v in tbl.items():
            st.markdown(f"**{k}**: `{v}`")

    with c2:
        metrics = meta.get("metrics",{})
        aug = metrics.get("aug2025_oos",{"rmse":712,"mape":3.97,"bias":0})
        may = metrics.get("may2026_benchmark",{"rmse":810,"mape":5.42,"bias":68})

        fig5 = go.Figure()
        vers   = ["V1 (wrong target)","V3 (correct target)","V4 (+ solar)"]
        aug_r  = [627, 730, 712]
        may_r  = [645, 785, 810]
        fig5.add_trace(go.Bar(name="Aug 2025 OOS",x=vers,y=aug_r,
            marker_color=["#9E9E9E","#2196F3","#4CAF50"]))
        fig5.add_trace(go.Bar(name="May 2026",x=vers,y=may_r,
            marker_color=["#616161","#1565C0","#388E3C"],opacity=0.7))
        fig5.update_layout(**PLOT_LAYOUT,barmode="group",
            title="RMSE by version (lower=better)",height=200)
        st.plotly_chart(fig5,use_container_width=True)

    st.markdown("---")
    st.markdown("#### SHAP feature importance (Aug 2025 OOS)")
    top = [
        ("dawn_temp_x_HDD",590),("solar_elev",500),("load_lag_6h",360),
        ("hour_raw",270),("load_lag_12h",250),("CDD_GON",210),
        ("is_peak_hour",200),("load_lag_7h",200),("dayofweek_raw",170),
        ("solar_gen_proxy_t6",135),("hour_x_HDD",130),("solar_elev_t6",125),
        ("hour_x_CDD",120),("CDD_OXC",110),("dawn_temp",90),
    ]
    solar = {"solar_elev","solar_elev_t6","solar_gen_proxy_t6"}
    df_shap = pd.DataFrame(top,columns=["feature","shap"])
    colors_shap = ["#FF9800" if f in solar else "#2196F3"
                   for f in df_shap["feature"]]
    fig6 = go.Figure(go.Bar(
        x=df_shap["shap"],y=df_shap["feature"],
        orientation="h",marker_color=colors_shap,opacity=0.85,
    ))
    fig6.update_layout(**PLOT_LAYOUT,height=300,
        title="Mean |SHAP| — orange = solar features",
        xaxis_title="Mean |SHAP value|")
    fig6.update_yaxes(autorange="reversed")
    st.plotly_chart(fig6,use_container_width=True)

    st.markdown("#### Hourly bias — V3 vs V4")
    hours   = list(range(24))
    v3_bias = [-86,-49,71,100,56,-25,17,-416,-321,-213,-130,-207,-185,-43,-72,44,-30,80,154,233,102,76,85,-114]
    v4_bias = [-58,29,12,102,123,-10,-56,-240,-183,-112,-165,-105,23,64,-215,-1,186,43,208,172,60,77,122,-75]
    fig7 = go.Figure()
    fig7.add_trace(go.Scatter(x=hours,y=v3_bias,name="V3",
        line=dict(color="#FF9800",width=1.5),mode="lines+markers",
        marker=dict(size=4)))
    fig7.add_trace(go.Scatter(x=hours,y=v4_bias,name="V4",
        line=dict(color="#4CAF50",width=1.5),mode="lines+markers",
        marker=dict(size=4)))
    fig7.add_hline(y=0,line_color="white",line_width=0.5)
    fig7.update_layout(**PLOT_LAYOUT,height=180,
        title="Hourly bias ET — V4 flatter at 7-12 AM (solar hours)",
        xaxis_title="Hour ET",yaxis_title="Bias (MW)")
    st.plotly_chart(fig7,use_container_width=True)

# ══════════════════════════════════════════════════════════════════════
# TAB 4 — AIRFLOW MONITOR
# ══════════════════════════════════════════════════════════════════════
with tab4:
    DAGS = ["forecast_dag","retrain_dag"]

    st.markdown("#### DAG status")
    cols = st.columns(2)
    for i,dag_id in enumerate(DAGS):
        info = af_get(f"dags/{dag_id}")
        runs = af_get(f"dags/{dag_id}/dagRuns?limit=1&order_by=-start_date")
        with cols[i]:
            if info:
                paused  = info.get("is_paused",True)
                lr = (runs or {}).get("dag_runs",[])
                lr = lr[0] if lr else {}
                state   = lr.get("state","—")
                start   = lr.get("start_date","—")
                end     = lr.get("end_date","—")
                dur     = fmt_dur(start,end)
                badge   = state_badge(state)
                pause_b = "🔴 paused" if paused else "🟢 active"
                st.markdown(f"""
<div style='background:#1e2130;border-radius:8px;padding:12px 14px;margin-bottom:8px'>
  <div style='display:flex;justify-content:space-between;align-items:center'>
    <span style='font-size:14px;font-weight:500'>{dag_id}</span>
    {badge}
  </div>
  <div style='font-size:11px;color:#666;margin-top:4px'>{pause_b} · last: {str(start)[:16]} · dur: {dur}</div>
</div>""",unsafe_allow_html=True)
            else:
                st.warning(f"Cannot reach Airflow for {dag_id}")

    st.markdown("---")
    c1,c2,c3 = st.columns([1,1,2])

    with c1:
        st.markdown("#### Trigger forecast")
        if st.button("▶ Run forecast_dag now", type="primary",
                     use_container_width=True):
            status,resp = af_post("dags/forecast_dag/dagRuns",
                {"logical_date": datetime.now(timezone.utc).isoformat(),
                 "conf":{}})
            if status in (200,201):
                st.success(f"Triggered: {resp.get('dag_run_id','')[-15:]}")
            else:
                st.error(f"Failed ({status})")

    with c2:
        st.markdown("#### Trigger retrain")
        if st.button("🔁 Run retrain_dag now", use_container_width=True):
            status,resp = af_post("dags/retrain_dag/dagRuns",
                {"logical_date": datetime.now(timezone.utc).isoformat(),
                 "conf":{}})
            if status in (200,201):
                st.success(f"Triggered: {resp.get('dag_run_id','')[-15:]}")
            else:
                st.error(f"Failed ({status})")

    with c3:
        st.markdown("#### Promotion threshold")
        st.caption("Retrain promotes if rolling 4-week MAE improves by more than this amount")
        st.slider("Threshold (MW)", 5, 50, 10, 5,
                  help="Default: 10 MW. Lower = more aggressive promotion.")

    st.markdown("---")
    st.markdown("#### Run history")
    dag_sel = st.selectbox("DAG", DAGS, key="dag_sel_hist")
    n_runs  = st.slider("Runs", 5, 30, 10, 5, key="n_runs")
    runs_data = af_get(f"dags/{dag_sel}/dagRuns?limit={n_runs}&order_by=-start_date")

    if runs_data and runs_data.get("dag_runs"):
        rows = []
        for r in runs_data["dag_runs"]:
            rows.append({
                "run_id":  r.get("dag_run_id","")[-25:],
                "state":   r.get("state",""),
                "start":   str(r.get("start_date",""))[:16],
                "end":     str(r.get("end_date",""))[:16],
                "duration": fmt_dur(r.get("start_date"),r.get("end_date")),
                "type":    r.get("run_type",""),
            })
        df_runs = pd.DataFrame(rows)
        st.dataframe(df_runs,use_container_width=True,hide_index=True,height=220)

        run_ids = [r["dag_run_id"] for r in runs_data["dag_runs"]]
        sel_run = st.selectbox("Run for task detail", run_ids,
                               format_func=lambda x: x[-25:])
        if sel_run:
            td = af_get(f"dags/{dag_sel}/dagRuns/{sel_run}/taskInstances")
            if td and td.get("task_instances"):
                tlist = td["task_instances"]
                durs  = []
                for t in tlist:
                    s = t.get("start_date"); e = t.get("end_date")
                    d = 0
                    if s and e and str(e) not in ("None","nan"):
                        try: d = (pd.Timestamp(e)-pd.Timestamp(s)).total_seconds()
                        except: pass
                    durs.append(d)
                max_d = max(durs) if durs else 1

                html_tasks = ""
                for t,d in zip(tlist,durs):
                    col  = task_color(t.get("state",""))
                    pct  = int(d/max_d*100) if max_d else 0
                    dur_s = (f"{int(d)}s" if d < 60 else f"{int(d//60)}m") if d else "—"
                    html_tasks += f"""
<div class="task-row">
  <div style="width:8px;height:8px;border-radius:50%;background:{col};flex-shrink:0"></div>
  <div class="task-name">{t.get('task_id','')}</div>
  <div class="task-bar-bg"><div class="task-bar-fill" style="width:{pct}%;background:{col}"></div></div>
  <div class="task-dur">{dur_s}</div>
</div>"""
                st.markdown(html_tasks, unsafe_allow_html=True)
    else:
        st.info("No runs found or Airflow unavailable.")

    # Retrain history from DB
    st.markdown("---")
    st.markdown("#### Retrain history (from DB)")
    df_ret = db_query("""
        SELECT fetch_start_dt, status, notes
        FROM raw_ingest_log
        WHERE source = 'retrain_dag'
        ORDER BY fetch_start_dt DESC LIMIT 15
    """)
    if not df_ret.empty:
        df_ret["fetch_start_dt"] = pd.to_datetime(
            df_ret["fetch_start_dt"]).dt.strftime("%m-%d %H:%M")
        def parse_note(n):
            try:
                d = json.loads(n)
                imp = d.get("improvement_mw",0)
                prom = "✅ promoted" if d.get("promoted") else "❌ not promoted"
                return f"{prom} · Δ{imp:+.0f} MW · baseline {d.get('baseline_mae','?')} MW"
            except: return str(n)[:80]
        df_ret["summary"] = df_ret["notes"].apply(parse_note)
        st.dataframe(
            df_ret[["fetch_start_dt","status","summary"]],
            use_container_width=True, hide_index=True, height=200
        )
    else:
        st.info("No retrain history yet.")

# ══════════════════════════════════════════════════════════════════════
# TAB 5 — LOGS
# ══════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown("#### Task log viewer")
    c1,c2,c3 = st.columns(3)
    with c1:
        log_dag = st.selectbox("DAG",DAGS,key="log_dag")
    with c2:
        TASKS = {
            "forecast_dag": ["fetch_isone_demand","fetch_openmeteo_weather",
                             "validate_raw_rows","recompute_features","run_inference"],
            "retrain_dag":  ["check_data_sufficiency","compute_rolling_baseline",
                             "fetch_fresh_weather","train_candidate",
                             "evaluate_candidate","promote_if_better","notify_result"],
        }
        log_task = st.selectbox("Task", TASKS.get(log_dag,[]),key="log_task")
    with c3:
        runs_for_log = af_get(
            f"dags/{log_dag}/dagRuns?limit=10&order_by=-start_date")
        run_ids_log = [r["dag_run_id"] for r in
                       (runs_for_log or {}).get("dag_runs",[])]
        log_run = st.selectbox("Run", run_ids_log or ["—"],
                               format_func=lambda x: x[-25:], key="log_run")

    col_a,col_b = st.columns([1,4])
    with col_a:
        fetch_btn = st.button("📥 Fetch log", type="primary")
    with col_b:
        try_num = st.number_input("Try #",1,5,1,key="try_num")

    if fetch_btn and log_run != "—":
        t = get_airflow_token()
        if t:
            r = requests.get(
                f"{AIRFLOW_BASE}/api/v2/dags/{log_dag}/dagRuns/{log_run}"
                f"/taskInstances/{log_task}/logs/{int(try_num)}",
                headers={"Authorization": f"Bearer {t}"}, timeout=10
            )
            log_text = r.text if r.status_code == 200 else f"Error {r.status_code}"
            st.session_state["log_text"] = log_text
        else:
            st.error("Cannot get Airflow token")

    log_text = st.session_state.get("log_text","")
    if log_text:
        lines = log_text.split("\n")[-80:]
        colored = []
        for l in lines:
            if "ERROR" in l or "FAIL" in l:
                colored.append(f'<span style="color:#f44336">{l}</span>')
            elif "WARNING" in l:
                colored.append(f'<span style="color:#FF9800">{l}</span>')
            elif "INFO" in l:
                colored.append(f'<span style="color:#8b949e">{l}</span>')
            else:
                colored.append(l)
        st.markdown(
            f'<div class="log-box">{"<br>".join(colored)}</div>',
            unsafe_allow_html=True
        )
        st.download_button(
            "⬇ Download full log", log_text,
            file_name=f"{log_dag}_{log_task}.log", mime="text/plain"
        )
    else:
        st.markdown(
            '<div class="log-box" style="color:#444">select dag / task / run then click fetch log</div>',
            unsafe_allow_html=True
        )

    st.markdown("---")
    st.markdown("#### Raw ingest log (last 20)")
    df_log = db_query("""
        SELECT ingest_id::text, source, fetch_start_dt, status, notes
        FROM raw_ingest_log
        ORDER BY fetch_start_dt DESC LIMIT 20
    """)
    if not df_log.empty:
        df_log["fetch_start_dt"] = pd.to_datetime(
            df_log["fetch_start_dt"]).dt.strftime("%m-%d %H:%M")
        df_log["notes"] = df_log["notes"].apply(
            lambda x: str(x)[:60]+"…" if x and len(str(x))>60 else str(x))
        st.dataframe(df_log,use_container_width=True,hide_index=True,height=250)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    f"🕐 {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · "
    "xgb_v4 · 64 features · solar position · 6h-ahead · "
    "weekly retrain every Sunday"
)
