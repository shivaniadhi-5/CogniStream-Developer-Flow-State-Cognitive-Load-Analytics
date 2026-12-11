import os
import subprocess
import sys
import time

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

from utils_data import (
    MIN_DEVELOPERS,
    MIN_SESSIONS,
    REQUIRED_COLUMNS,
    calculate_score,
    summarize,
)

API_BASE_URL = os.getenv("COGNISTREAM_API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="CogniStream AI | Developer Flow & Cognitive Load",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ------------------------------------------------------------
# Visual design
# ------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        color: #EDF3FF;
        background:
            radial-gradient(circle at 88% 2%, rgba(61, 81, 150, 0.30), transparent 32%),
            linear-gradient(145deg, #070D19, #0C1628 65%, #101329);
    }
    [data-testid="stSidebar"] {
        background: #0C1729;
        border-right: 1px solid #263854;
    }
    .block-container {
        max-width: 1550px;
        padding-top: 1.8rem;
        padding-bottom: 3rem;
    }
    h1, h2, h3 {
        color: #F4F7FF !important;
        letter-spacing: -0.025em;
    }
    .hero {
        padding: 1.7rem 2rem;
        border: 1px solid rgba(116, 161, 230, 0.27);
        border-radius: 22px;
        background: linear-gradient(
            115deg,
            rgba(29, 56, 91, 0.92),
            rgba(16, 27, 48, 0.92) 65%,
            rgba(46, 35, 82, 0.78)
        );
        box-shadow: 0 16px 55px rgba(0, 0, 0, 0.20);
        margin-bottom: 1rem;
    }
    .eyebrow {
        color: #65E8DB;
        font-weight: 700;
        font-size: 0.72rem;
        letter-spacing: 0.18em;
        text-transform: uppercase;
    }
    .hero-title {
        margin-top: 0.45rem;
        font-size: 2.3rem;
        line-height: 1.15;
        font-weight: 800;
        color: #F7FAFF;
    }
    .hero-subtitle {
        margin-top: 0.65rem;
        color: #B6C8E4;
        font-size: 1rem;
        max-width: 860px;
    }
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, rgba(25, 43, 68, 0.92), rgba(17, 26, 45, 0.96));
        border: 1px solid #2B3D58;
        border-radius: 16px;
        padding: 18px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.12);
    }
    [data-testid="stMetricLabel"] { color: #B7C8E1; }
    [data-testid="stMetricValue"] { color: #F6FAFF; }
    [data-testid="stTabs"] [role="tablist"] { gap: 8px; }
    [data-testid="stTabs"] [role="tab"] {
        background: #122036;
        border-radius: 10px 10px 0 0;
        padding: 10px 16px;
    }
    [data-testid="stTabs"] [aria-selected="true"] {
        color: #69E6DA;
        border-bottom: 2px solid #69E6DA;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

COLORS = {
    "cyan": "#53DCEC",
    "teal": "#64E4C9",
    "violet": "#A992FF",
    "amber": "#FFBF78",
    "rose": "#FF7B9C",
    "text": "#EDF3FF",
    "muted": "#AABCD7",
    "grid": "#273A55",
}

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def style_chart(fig, height=370):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Arial, sans-serif", color=COLORS["text"], size=12),
        height=height,
        margin=dict(l=12, r=12, t=55, b=15),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    fig.update_xaxes(gridcolor=COLORS["grid"], zeroline=False)
    fig.update_yaxes(gridcolor=COLORS["grid"], zeroline=False)
    return fig


def show_chart(fig, height=370):
    st.plotly_chart(style_chart(fig, height), use_container_width=True)


def show_no_groups():
    st.info("No groups meet the display threshold. Expand the filters or use a larger approved dataset.")


def ensure_backend_running():
    """Checks if FastAPI is up; if not, launches backend.py with the active Python interpreter."""
    try:
        resp = requests.get(f"{API_BASE_URL}/api/health", timeout=1.5)
        if resp.status_code == 200:
            return resp.json(), None
    except Exception:
        pass

    backend_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "backend.py")
    if not os.path.exists(backend_file):
        return None, f"backend.py not found in {os.path.dirname(backend_file)}"

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=os.path.dirname(backend_file),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    for _ in range(24):
        if proc.poll() is not None:
            _, err_output = proc.communicate()
            return None, err_output or "Backend process exited unexpectedly."
        try:
            resp = requests.get(f"{API_BASE_URL}/api/health", timeout=1)
            if resp.status_code == 200:
                return resp.json(), None
        except Exception:
            time.sleep(0.5)

    return None, "Backend timed out while booting on port 8000."


@st.cache_data(ttl=120)
def fetch_from_backend(source_mode: str, file_bytes: bytes = None, filename: str = None):
    url = f"{API_BASE_URL}/api/process-dataset"
    params = {"source_mode": source_mode, "persist_to_db": True}
    if source_mode == "upload" and file_bytes is not None:
        files = {"file": (filename, file_bytes, "text/csv")}
        resp = requests.post(url, params=params, files=files, timeout=120)
    else:
        resp = requests.post(url, params=params, timeout=120)

    if resp.status_code != 200:
        detail = resp.json().get("detail", resp.text)
        raise RuntimeError(detail)
    return resp.json()


# ------------------------------------------------------------
# Sidebar & Backend Connection
# ------------------------------------------------------------
with st.sidebar:
    st.markdown("## ◈ CogniStream AI")
    st.caption("Full-Stack Telemetry, Explainable ML & GenAI Platform")

    with st.spinner("Connecting to FastAPI AI Backend..."):
        health, boot_error = ensure_backend_running()

    if health:
        st.success(f"Backend API: Online (v{health.get('version', '3.0')})")
    else:
        st.error("Backend failed to start. Exact error:")
        st.code(boot_error, language="text")
        st.stop()

    st.divider()

    source = st.radio("Data source", ["Synthetic demonstration", "Upload CSV"])

    if source == "Upload CSV":
        uploaded_file = st.file_uploader("Upload a work-session CSV", type=["csv"])
        st.caption("Use pseudonymous IDs and only data you are authorized to process.")
        if uploaded_file is None:
            st.info("Upload a CSV to send to the backend AI pipeline.")
            st.stop()
        try:
            payload = fetch_from_backend("upload", uploaded_file.getvalue(), uploaded_file.name)
        except Exception as exc:
            st.error(f"Backend validation error: {exc}")
            st.stop()
    else:
        try:
            payload = fetch_from_backend("demo")
        except Exception as exc:
            st.error(f"Backend error: {exc}")
            st.stop()

    quality = payload["quality"]
    model_metrics = payload["model_metrics"]
    data = pd.DataFrame(payload["records"])
    data["start_time"] = pd.to_datetime(data["start_time"])
    data["date"] = data["start_time"].dt.date
    data["hour"] = data["start_time"].dt.hour
    data["weekday"] = data["start_time"].dt.day_name()

    st.divider()
    st.markdown("### Explore")

    min_date = data["date"].min()
    max_date = data["date"].max()

    date_range = st.date_input(
        "Date range — UTC",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    team_options = sorted(data["team"].unique().tolist())
    selected_teams = st.multiselect("Teams", team_options, default=team_options)

    task_options = sorted(data["task_type"].unique().tolist())
    selected_tasks = st.multiselect("Task types", task_options, default=task_options)

    st.divider()
    gemini_api_key = st.text_input(
        "Gemini API Key (Optional)",
        type="password",
        help="Optional: enables live Gemini 2.5 Flash executive briefings in the AI Coach tab.",
    )
    st.caption("Privacy-first analytics. Never for employee ranking or clinical diagnosis.")


if not isinstance(date_range, (tuple, list)) or len(date_range) != 2:
    st.info("Select both a start date and an end date.")
    st.stop()

start_date, end_date = date_range

filtered = data[
    (data["date"] >= start_date)
    & (data["date"] <= end_date)
    & data["team"].isin(selected_teams)
    & data["task_type"].isin(selected_tasks)
].copy()

if filtered.empty:
    st.warning("No sessions match the selected filters.")
    st.stop()

if len(filtered) < MIN_SESSIONS or filtered["developer_id"].nunique() < MIN_DEVELOPERS:
    st.warning(f"Select at least {MIN_SESSIONS} sessions involving {MIN_DEVELOPERS} distinct contributors.")
    st.stop()


# ------------------------------------------------------------
# Header and KPIs
# ------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">Multi-Model AI Developer Experience Intelligence</div>
        <div class="hero-title">Make space for deeper work.</div>
        <div class="hero-subtitle">
            Powered by FastAPI, Histogram Gradient Boosting, Isolation Forest anomaly detection,
            SHAP explainability, and Gemini AI executive synthesis.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

hours = filtered["duration_minutes"].sum() / 60.0
focus_share = filtered["focus_minutes"].sum() / filtered["duration_minutes"].sum()
interruption_rate = filtered["interruptions"].sum() / hours
switch_rate = filtered["context_switches"].sum() / hours
anomaly_count = int(filtered["is_anomaly"].sum())

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Flow Index", f"{filtered['flow_score'].mean():.1f} / 100")
k2.metric("Cognitive Load Index", f"{filtered['cognitive_load_index'].mean():.1f} / 100")
k3.metric("Reported Focus Share", f"{focus_share * 100:.1f}%")
k4.metric("Interruptions / hr", f"{interruption_rate:.2f}")
k5.metric("AI Anomalies Flagged", f"{anomaly_count:,}", help="Detected via Isolation Forest")

st.caption(
    f"{filtered['developer_id'].nunique():,} pseudonymous contributors  ·  "
    f"{len(filtered):,} sessions ({hours:,.1f} hrs)  ·  Persisted in SQLite"
)

overview_tab, patterns_tab, signals_tab, ml_tab, coach_tab, quality_tab = st.tabs(
    [
        "Overview",
        "Flow patterns",
        "Workload & scenario",
        "Explainable ML & Anomalies",
        "AI Executive Coach",
        "Architecture & Data",
    ]
)


# ------------------------------------------------------------
# Tab 1: Overview
# ------------------------------------------------------------
with overview_tab:
    st.subheader("The big picture")
    daily = summarize(filtered, ["date"])
    tasks = summarize(filtered, ["task_type"])

    left, right = st.columns([1.25, 1])
    with left:
        if daily.empty:
            show_no_groups()
        else:
            daily = daily.sort_values("date")
            fig = px.line(
                daily,
                x="date",
                y="average_score",
                markers=True,
                hover_data={"sessions": True, "contributors": True, "average_score": ":.1f"},
                labels={"date": "Date", "average_score": "Average Flow Index"},
                title="Illustrative flow index over time",
            )
            fig.update_traces(line=dict(color=COLORS["cyan"], width=3), marker=dict(size=6))
            fig.update_yaxes(range=[0, 100])
            show_chart(fig)

    with right:
        if tasks.empty:
            show_no_groups()
        else:
            tasks = tasks.sort_values("average_score")
            fig = px.bar(
                tasks,
                x="average_score",
                y="task_type",
                orientation="h",
                color="average_score",
                color_continuous_scale=["#5846A5", "#8D7DE0", "#53DCEC"],
                hover_data={"sessions": True, "contributors": True, "average_score": ":.1f"},
                labels={"average_score": "Average Index", "task_type": "Task Type"},
                title="Index by task type",
            )
            fig.update_layout(coloraxis_showscale=False)
            fig.update_xaxes(range=[0, 100])
            show_chart(fig)


# ------------------------------------------------------------
# Tab 2: Flow patterns
# ------------------------------------------------------------
with patterns_tab:
    st.subheader("When do session patterns differ?")
    heat = summarize(filtered, ["weekday", "hour"])

    distribution_data = filtered.copy()
    distribution_data["score_band"] = pd.cut(
        distribution_data["flow_score"],
        bins=[-0.01, 20, 40, 60, 80, 100],
        labels=["0–20", "20–40", "40–60", "60–80", "80–100"],
        include_lowest=True,
    ).astype("string")
    distribution = summarize(distribution_data, ["score_band"])

    left, right = st.columns([1.25, 1])
    with left:
        if heat.empty:
            show_no_groups()
        else:
            values = heat.pivot(index="weekday", columns="hour", values="average_score").reindex(
                index=DAYS, columns=range(24)
            )
            counts = heat.pivot(index="weekday", columns="hour", values="sessions").reindex(
                index=DAYS, columns=range(24)
            )
            fig = go.Figure(
                data=go.Heatmap(
                    z=values.to_numpy(),
                    x=list(range(24)),
                    y=DAYS,
                    customdata=counts.to_numpy(),
                    colorscale=[[0.0, "#19263D"], [0.5, "#7768C9"], [1.0, "#58E0CD"]],
                    zmin=0,
                    zmax=100,
                    hoverongaps=False,
                    colorbar=dict(title="Index"),
                    hovertemplate=(
                        "Day: %{y}<br>Start hour UTC: %{x}:00<br>"
                        "Average index: %{z:.1f}<br>Sessions: %{customdata:.0f}<extra></extra>"
                    ),
                )
            )
            fig.update_layout(title="Index by day and start hour")
            fig.update_xaxes(title="Session start hour — UTC", dtick=2)
            fig.update_yaxes(title="", autorange="reversed")
            show_chart(fig, height=400)

    with right:
        if distribution.empty:
            show_no_groups()
        else:
            fig = px.bar(
                distribution,
                x="score_band",
                y="sessions",
                color_discrete_sequence=[COLORS["violet"]],
                hover_data={"contributors": True},
                labels={"score_band": "Index Band", "sessions": "Sessions"},
                title="Distribution of session scores",
            )
            show_chart(fig, height=400)


# ------------------------------------------------------------
# Tab 3: Workload signals & Scenario
# ------------------------------------------------------------
with signals_tab:
    st.subheader("Understand work-session signals")
    task_signals = summarize(filtered, ["task_type"])

    if task_signals.empty:
        show_no_groups()
    else:
        signal_chart = task_signals.melt(
            id_vars=["task_type", "sessions", "contributors"],
            value_vars=["interruptions_per_hour", "switches_per_hour"],
            var_name="signal",
            value_name="events_per_hour",
        )
        signal_chart["signal"] = signal_chart["signal"].replace(
            {"interruptions_per_hour": "Interruptions", "switches_per_hour": "Context switches"}
        )
        fig = px.bar(
            signal_chart,
            x="task_type",
            y="events_per_hour",
            color="signal",
            barmode="group",
            color_discrete_map={"Interruptions": COLORS["amber"], "Context switches": COLORS["cyan"]},
            hover_data=["sessions", "contributors"],
            labels={"task_type": "Task type", "events_per_hour": "Events per session hour"},
            title="Event rates by task type",
        )
        show_chart(fig, height=400)

    st.divider()
    st.markdown("### Scenario explorer")
    s1, s2 = st.columns(2)
    with s1:
        interruption_reduction = st.slider("Hypothetical interruption reduction", 0, 50, 10, 5, format="%d%%")
    with s2:
        switch_reduction = st.slider("Hypothetical context-switch reduction", 0, 50, 10, 5, format="%d%%")

    scenario = filtered.copy()
    scenario["interruptions"] = scenario["interruptions"] * (1 - interruption_reduction / 100.0)
    scenario["context_switches"] = scenario["context_switches"] * (1 - switch_reduction / 100.0)

    scenario_score = calculate_score(scenario).mean()
    current_score = filtered["flow_score"].mean()

    m1, m2 = st.columns(2)
    m1.metric("Current illustrative index", f"{current_score:.1f}")
    m2.metric("Scenario index", f"{scenario_score:.1f}", delta=f"{scenario_score - current_score:+.1f} points")


# ------------------------------------------------------------
# Tab 4: Explainable ML, Model Benchmark & Anomaly Detection
# ------------------------------------------------------------
with ml_tab:
    st.subheader("Multi-Model AI Evaluation & Anomaly Detection")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("HistGradientBoosting Acc.", f"{model_metrics['hgb_accuracy'] * 100:.1f}%")
    m2.metric("RandomForest Benchmark", f"{model_metrics['rf_accuracy'] * 100:.1f}%")
    m3.metric("5-Fold CV F1 Score", f"{model_metrics['cv_f1_mean']:.3f} ± {model_metrics['cv_f1_std']:.3f}")
    m4.metric("Flow Regressor R²", f"{model_metrics['score_r2']:.3f}")
    m5.metric("Score MAE", f"±{model_metrics['score_mae']:.2f} pts")

    c_left, c_right = st.columns([1, 1])
    with c_left:
        state_counts = filtered["predicted_state"].value_counts().reset_index()
        state_counts.columns = ["state", "sessions"]
        fig_state = px.pie(
            state_counts,
            names="state",
            values="sessions",
            hole=0.45,
            color_discrete_sequence=[COLORS["teal"], COLORS["cyan"], COLORS["amber"], COLORS["rose"]],
            title="Predicted Work-State Distribution",
        )
        show_chart(fig_state, height=340)

    with c_right:
        sample_scatter = filtered.sample(min(len(filtered), 600), random_state=42).copy()
        sample_scatter["Status"] = sample_scatter["is_anomaly"].map({1: "Anomaly (Outlier)", 0: "Normal Session"})
        fig_anom = px.scatter(
            sample_scatter,
            x="cognitive_load_index",
            y="flow_score",
            color="Status",
            color_discrete_map={"Normal Session": COLORS["cyan"], "Anomaly (Outlier)": COLORS["rose"]},
            hover_data=["task_type", "duration_minutes", "interruptions"],
            labels={"cognitive_load_index": "Cognitive Load Index", "flow_score": "Flow Score"},
            title="Isolation Forest Anomaly Detection (Flow vs. Cognitive Load)",
        )
        show_chart(fig_anom, height=340)

    st.divider()
    st.markdown("### Live Single-Session Simulator with SHAP Explainability")
    c1, c2, c3, c4, c5 = st.columns(5)
    sim_dur = c1.number_input("Duration (mins)", 15, 480, 90, step=15)
    sim_foc = c2.number_input("Focus (mins)", 0, 480, 75, step=5)
    sim_int = c3.number_input("Interruptions", 0, 50, 2)
    sim_sw = c4.number_input("Context Switches", 0, 100, 4)
    sim_hr = c5.slider("Start Hour (UTC)", 0, 23, 10)

    if st.button("Run Explainable AI Prediction", type="primary"):
        if sim_foc > sim_dur:
            st.error("Focus minutes cannot exceed session duration.")
        else:
            res = requests.post(
                f"{API_BASE_URL}/api/predict-session",
                json={
                    "duration_minutes": sim_dur,
                    "focus_minutes": sim_foc,
                    "interruptions": sim_int,
                    "context_switches": sim_sw,
                    "start_hour": sim_hr,
                },
                timeout=10,
            ).json()

            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Predicted State", res["predicted_state"])
            r2.metric("ML Flow Score", f"{res['predicted_flow_score']} / 100")
            r3.metric("Cognitive Load", f"{res['cognitive_load_index']} / 100")
            r4.metric("Anomaly Flag", "Yes (Outlier)" if res["is_anomaly"] else "Normal")

            st.info(f"**AI Recommendation:** {res['recommendation']}")

            shap_df = pd.DataFrame(
                list(res["shap_contributions"].items()),
                columns=["Feature", "SHAP Impact (pts)"],
            ).sort_values("SHAP Impact (pts)")
            shap_df["Direction"] = shap_df["SHAP Impact (pts)"].apply(
                lambda v: "Increases Flow" if v >= 0 else "Reduces Flow"
            )
            fig_shap = px.bar(
                shap_df,
                x="SHAP Impact (pts)",
                y="Feature",
                orientation="h",
                color="Direction",
                color_discrete_map={"Increases Flow": COLORS["teal"], "Reduces Flow": COLORS["rose"]},
                title="SHAP Feature Attribution (Why the model predicted this score)",
            )
            show_chart(fig_shap, height=320)


# ------------------------------------------------------------
# Tab 5: AI Executive Coach (Gemini 2.5 Flash + Fallback)
# ------------------------------------------------------------
with coach_tab:
    st.subheader("AI Executive Workflow Coach")
    st.write(
        "Synthesizes aggregated, privacy-safe cohort metrics into actionable engineering "
        "workflow recommendations using Gemini 2.5 Flash structured outputs."
    )

    task_summary = summarize(filtered, ["task_type"]).sort_values("average_score", ascending=False)
    top_task = task_summary.iloc[0]["task_type"] if not task_summary.empty else "Coding"
    low_task = task_summary.iloc[-1]["task_type"] if not task_summary.empty else "Meetings"

    if st.button("Generate AI Team-Health Briefing", type="primary"):
        with st.spinner("Synthesizing cognitive load & flow telemetry..."):
            briefing = requests.post(
                f"{API_BASE_URL}/api/ai-briefing",
                json={
                    "total_sessions": int(len(filtered)),
                    "contributors": int(filtered["developer_id"].nunique()),
                    "avg_flow_score": float(filtered["flow_score"].mean()),
                    "avg_cognitive_load": float(filtered["cognitive_load_index"].mean()),
                    "interruption_rate": float(interruption_rate),
                    "switch_rate": float(switch_rate),
                    "anomaly_count": anomaly_count,
                    "top_task_type": str(top_task),
                    "lowest_task_type": str(low_task),
                    "api_key": gemini_api_key or None,
                },
                timeout=25,
            ).json()

            st.caption(f"Engine: **{briefing.get('engine')}**  ·  Burnout Risk: **{briefing.get('burnout_risk_level')}**")
            st.success(f"**Executive Headline:** {briefing.get('executive_headline')}")

            col_f, col_i = st.columns(2)
            with col_f:
                st.markdown("#### Key Telemetry Findings")
                for item in briefing.get("key_findings", []):
                    st.markdown(f"* {item}")
            with col_i:
                st.markdown("#### Recommended Workflow Interventions")
                for item in briefing.get("recommended_interventions", []):
                    st.markdown(f"* {item}")


# ------------------------------------------------------------
# Tab 6: Architecture & Data
# ------------------------------------------------------------
with quality_tab:
    st.subheader("System Architecture & Data Quality")

    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Input rows", f"{quality['input_rows']:,}")
    q2.metric("Invalid rows", f"{quality['invalid_rows']:,}")
    q3.metric("Exact duplicates removed", f"{quality['duplicate_rows']:,}")
    q4.metric("Valid rows", f"{quality['valid_rows']:,}")

    st.markdown(
        f"""
        **Full-Stack AI Architecture**
        * **Frontend (Presentation Layer):** Streamlit + Plotly multi-tab dashboard (`app.py`).
        * **Backend (API & Inference Layer):** FastAPI REST service (`backend.py`) with interactive Swagger docs at `{API_BASE_URL}/docs`.
        * **Supervised ML & Benchmarking:** `HistGradientBoostingClassifier` benchmarked against `RandomForestClassifier` with 5-fold cross-validation, paired with `HistGradientBoostingRegressor`.
        * **Unsupervised Anomaly Detection:** `IsolationForest` flags atypical session strain and fragmentation outliers.
        * **Explainable AI (XAI):** `shap.TreeExplainer` computes per-feature SHAP impact values for live session simulations.
        * **Generative AI Coach:** `google-genai` (`gemini-2.5-flash`) with Pydantic structured outputs generates executive workflow recommendations.
        * **Database Layer:** SQLite (`cognistream.db`) persists validated sessions, anomaly scores, and predicted states.
        """
    )

    st.markdown("**Expected CSV columns**")
    st.code(", ".join(REQUIRED_COLUMNS), language="text")

    csv_export = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Enriched Dataset & AI Predictions (CSV)",
        data=csv_export,
        file_name="cognistream_ai_enriched.csv",
        mime="text/csv",
    )
