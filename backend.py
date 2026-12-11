import io
import json
import os
import sqlite3
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split

from utils_data import (
    MIN_DEVELOPERS,
    MIN_SESSIONS,
    REQUIRED_COLUMNS,
    calculate_score,
    generate_demo_data,
    prepare_data,
)

# Optional SHAP import (falls back cleanly on Python 3.14)
try:
    import shap

    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

# Optional Gemini GenAI SDK integration
try:
    from google import genai
    from google.genai import types

    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

DB_PATH = "cognistream.db"

app = FastAPI(
    title="CogniStream AI & Telemetry Backend",
    description="Full-stack AI engine with Gradient Boosting, Isolation Forest anomalies, Feature Attribution, and Gemini AI insights.",
    version="3.0.1",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------
# Database Layer (SQLite)
# ------------------------------------------------------------
def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                developer_id TEXT,
                team TEXT,
                task_type TEXT,
                start_time TEXT,
                duration_minutes REAL,
                focus_minutes REAL,
                interruptions INTEGER,
                context_switches INTEGER,
                flow_score REAL,
                cognitive_load_index REAL,
                predicted_state TEXT,
                is_anomaly INTEGER,
                anomaly_score REAL,
                source_tag TEXT
            )
            """
        )


init_db()


# ------------------------------------------------------------
# Feature Engineering
# ------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    hours = (out["duration_minutes"] / 60.0).clip(lower=0.05)
    out["focus_ratio"] = (out["focus_minutes"] / out["duration_minutes"]).clip(0, 1)
    out["interruptions_per_hr"] = out["interruptions"] / hours
    out["switches_per_hr"] = out["context_switches"] / hours
    out["start_hour"] = pd.to_datetime(out["start_time"]).dt.hour
    out["is_late_night"] = out["start_hour"].apply(lambda h: 1 if (h >= 21 or h <= 5) else 0)
    out["fragmentation_index"] = (out["interruptions_per_hr"] * 0.6) + (out["switches_per_hr"] * 0.4)

    # Composite Cognitive Load Index (0-100)
    raw_load = (
        (out["interruptions_per_hr"] * 8.5)
        + (out["switches_per_hr"] * 4.2)
        + ((1.0 - out["focus_ratio"]) * 35.0)
        + (out["is_late_night"] * 12.0)
        + np.where(out["duration_minutes"] > 180, 10.0, 0.0)
    )
    out["cognitive_load_index"] = np.clip(raw_load, 0, 100).round(1)

    conditions = [
        (out["flow_score"] >= 72) & (out["cognitive_load_index"] < 45),
        (out["cognitive_load_index"] >= 68),
        (out["switches_per_hr"] >= 6.0) | (out["interruptions_per_hr"] >= 3.5),
    ]
    choices = ["Deep Flow", "Cognitive Overload", "Fragmented / Switching"]
    out["work_state"] = np.select(conditions, choices, default="Steady / Shallow Work")
    return out


# ------------------------------------------------------------
# Multi-Model AI Engine (Boosting + Anomaly + Attribution)
# ------------------------------------------------------------
class CogniAIEngine:
    def __init__(self):
        self.hgb_clf = HistGradientBoostingClassifier(
            learning_rate=0.08, max_leaf_nodes=31, random_state=42
        )
        self.rf_clf = RandomForestClassifier(n_estimators=120, max_depth=8, random_state=42)
        self.reg = HistGradientBoostingRegressor(
            learning_rate=0.08, max_leaf_nodes=31, random_state=42
        )
        self.anomaly_detector = IsolationForest(
            n_estimators=100, contamination=0.07, random_state=42
        )
        self.explainer = None
        self.feature_medians = {}

        self.feature_cols = [
            "duration_minutes",
            "focus_ratio",
            "interruptions_per_hr",
            "switches_per_hr",
            "start_hour",
            "is_late_night",
            "fragmentation_index",
        ]
        self.metrics = {}
        self.train_models()

    def train_models(self, df: Optional[pd.DataFrame] = None):
        if df is None:
            raw = generate_demo_data(seed=42)
            clean_df, _ = prepare_data(raw)
        else:
            clean_df = df.copy()

        featured = engineer_features(clean_df)
        X = featured[self.feature_cols]
        y_class = featured["work_state"]
        y_reg = featured["flow_score"]

        self.feature_medians = X.median().to_dict()

        X_train, X_test, yc_train, yc_test, yr_train, yr_test = train_test_split(
            X, y_class, y_reg, test_size=0.2, random_state=42
        )

        # 1. Supervised Classification & Regression
        self.hgb_clf.fit(X_train, yc_train)
        self.rf_clf.fit(X_train, yc_train)
        self.reg.fit(X_train, yr_train)

        # 2. Unsupervised Anomaly Detection
        self.anomaly_detector.fit(X_train)

        # 3. SHAP TreeExplainer if available
        if HAS_SHAP:
            self.explainer = shap.TreeExplainer(self.reg)

        hgb_preds = self.hgb_clf.predict(X_test)
        rf_preds = self.rf_clf.predict(X_test)
        reg_preds = self.reg.predict(X_test)

        cv_scores = cross_val_score(self.hgb_clf, X, y_class, cv=5, scoring="f1_weighted")
        perm = permutation_importance(self.hgb_clf, X_test, yc_test, n_repeats=5, random_state=42)
        importances = dict(
            zip(self.feature_cols, np.round(np.maximum(perm.importances_mean, 0), 4).tolist())
        )

        self.metrics = {
            "primary_model": "HistGradientBoosting (Classifier + Regressor)",
            "benchmark_model": "RandomForestClassifier",
            "anomaly_model": "IsolationForest (7% contamination threshold)",
            "attribution_engine": "SHAP TreeExplainer" if HAS_SHAP else "Marginal Feature Attribution",
            "training_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "hgb_accuracy": round(float(accuracy_score(yc_test, hgb_preds)), 4),
            "rf_accuracy": round(float(accuracy_score(yc_test, rf_preds)), 4),
            "cv_f1_mean": round(float(np.mean(cv_scores)), 4),
            "cv_f1_std": round(float(np.std(cv_scores)), 4),
            "score_r2": round(float(r2_score(yr_test, reg_preds)), 4),
            "score_mae": round(float(mean_absolute_error(yr_test, reg_preds)), 2),
            "feature_importance": importances,
            "last_trained_utc": datetime.now(timezone.utc).isoformat(),
        }

    def explain_row(self, X_row: pd.DataFrame) -> Dict[str, float]:
        if HAS_SHAP and self.explainer is not None:
            shap_vals = self.explainer.shap_values(X_row)[0]
            return dict(zip(self.feature_cols, np.round(shap_vals, 2).tolist()))

        # Native marginal feature contribution vs. cohort median baseline
        actual_pred = float(self.reg.predict(X_row)[0])
        contributions = {}
        for col in self.feature_cols:
            perturbed = X_row.copy()
            perturbed[col] = self.feature_medians[col]
            baseline_pred = float(self.reg.predict(perturbed)[0])
            contributions[col] = round(actual_pred - baseline_pred, 2)
        return contributions


ai_engine = CogniAIEngine()


# ------------------------------------------------------------
# Pydantic Schemas
# ------------------------------------------------------------
class SessionInput(BaseModel):
    duration_minutes: float = Field(..., ge=1, le=720)
    focus_minutes: float = Field(..., ge=0, le=720)
    interruptions: int = Field(..., ge=0)
    context_switches: int = Field(..., ge=0)
    start_hour: int = Field(10, ge=0, le=23)


class BriefingRequest(BaseModel):
    total_sessions: int
    contributors: int
    avg_flow_score: float
    avg_cognitive_load: float
    interruption_rate: float
    switch_rate: float
    anomaly_count: int
    top_task_type: str
    lowest_task_type: str
    api_key: Optional[str] = None


class BriefingSchema(BaseModel):
    executive_headline: str = Field(description="One-sentence executive summary of team cognitive health.")
    key_findings: List[str] = Field(description="3 concise data-backed observations from the metrics.")
    recommended_interventions: List[str] = Field(description="3 concrete workflow improvements for the team.")
    burnout_risk_level: str = Field(description="Low, Moderate, or Elevated based on cognitive load and anomalies.")


# ------------------------------------------------------------
# REST API Endpoints
# ------------------------------------------------------------
@app.get("/api/health")
def health_check():
    return {
        "status": "online",
        "service": "CogniStream AI Backend",
        "version": "3.0.1",
        "shap_installed": HAS_SHAP,
        "genai_sdk_installed": HAS_GENAI,
    }


@app.get("/api/model-metrics")
def get_model_metrics():
    return ai_engine.metrics


@app.post("/api/predict-session")
def predict_single_session(payload: SessionInput):
    if payload.focus_minutes > payload.duration_minutes:
        raise HTTPException(status_code=400, detail="focus_minutes cannot exceed duration_minutes.")

    hours = max(payload.duration_minutes / 60.0, 0.05)
    focus_ratio = payload.focus_minutes / payload.duration_minutes
    int_hr = payload.interruptions / hours
    sw_hr = payload.context_switches / hours
    is_late = 1 if (payload.start_hour >= 21 or payload.start_hour <= 5) else 0
    frag_idx = (int_hr * 0.6) + (sw_hr * 0.4)

    X_row = pd.DataFrame(
        [
            {
                "duration_minutes": payload.duration_minutes,
                "focus_ratio": focus_ratio,
                "interruptions_per_hr": int_hr,
                "switches_per_hr": sw_hr,
                "start_hour": payload.start_hour,
                "is_late_night": is_late,
                "fragmentation_index": frag_idx,
            }
        ]
    )

    pred_state = str(ai_engine.hgb_clf.predict(X_row)[0])
    pred_score = float(np.clip(ai_engine.reg.predict(X_row)[0], 0, 100))
    probs = dict(
        zip(
            ai_engine.hgb_clf.classes_.tolist(),
            np.round(ai_engine.hgb_clf.predict_proba(X_row)[0], 3).tolist(),
        )
    )

    is_anomaly = int(ai_engine.anomaly_detector.predict(X_row)[0] == -1)
    shap_contributions = ai_engine.explain_row(X_row)

    cog_load = float(
        np.clip(
            (int_hr * 8.5)
            + (sw_hr * 4.2)
            + ((1.0 - focus_ratio) * 35.0)
            + (is_late * 12.0)
            + (10.0 if payload.duration_minutes > 180 else 0.0),
            0,
            100,
        )
    )

    if pred_state == "Cognitive Overload":
        advice = "High cognitive strain detected. Recommend a 15-minute screen recovery break and batching notifications."
    elif pred_state == "Fragmented / Switching":
        advice = "Frequent context switching is fragmenting focus. Block a 45-minute no-chat window."
    elif pred_state == "Deep Flow":
        advice = "Optimal deep-work conditions sustained. Protect this time window for high-complexity architecture or coding."
    else:
        advice = "Steady work cadence. Well-suited for code reviews, documentation, or triage."

    return {
        "predicted_state": pred_state,
        "predicted_flow_score": round(pred_score, 1),
        "cognitive_load_index": round(cog_load, 1),
        "is_anomaly": bool(is_anomaly),
        "state_probabilities": probs,
        "shap_contributions": shap_contributions,
        "recommendation": advice,
    }


@app.post("/api/ai-briefing")
def generate_ai_briefing(req: BriefingRequest):
    effective_key = (req.api_key or os.getenv("GEMINI_API_KEY") or "").strip()

    if HAS_GENAI and effective_key:
        try:
            client = genai.Client(api_key=effective_key)
            prompt = f"""
            Analyze these aggregated, privacy-preserving software engineering telemetry metrics
            from CogniStream and generate an executive team-health briefing.
            Keep tone objective, non-punitive, and focused on workflow design (never individual ranking).

            Metrics:
            - Sessions Analyzed: {req.total_sessions} across {req.contributors} contributors
            - Mean Flow Index: {req.avg_flow_score:.1f} / 100
            - Mean Cognitive Load Index: {req.avg_cognitive_load:.1f} / 100
            - Interruptions per hour: {req.interruption_rate:.2f}
            - Context switches per hour: {req.switch_rate:.2f}
            - Statistical Anomalies Flagged (IsolationForest): {req.anomaly_count}
            - Highest-flow task category: {req.top_task_type}
            - Lowest-flow task category: {req.lowest_task_type}
            """
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=BriefingSchema,
                    temperature=0.3,
                ),
            )
            data = json.loads(response.text)
            data["engine"] = "Gemini 2.5 Flash (Structured Output)"
            return data
        except Exception as exc:
            fallback_note = f" (Fallback triggered: {str(exc)[:80]})"
    else:
        fallback_note = " (Local Heuristic Synthesis — add Gemini API key for LLM briefing)"

    risk = "Elevated" if (req.avg_cognitive_load >= 60 or req.interruption_rate >= 3.0) else (
        "Moderate" if req.avg_cognitive_load >= 42 else "Low"
    )

    return {
        "engine": f"CogniStream Heuristic Synthesizer{fallback_note}",
        "burnout_risk_level": risk,
        "executive_headline": (
            f"Team maintains a {req.avg_flow_score:.1f}/100 flow index with {risk.lower()} cognitive load "
            f"({req.avg_cognitive_load:.1f}/100) across {req.total_sessions:,} sessions."
        ),
        "key_findings": [
            f"Highest flow efficiency occurs during '{req.top_task_type}', whereas '{req.lowest_task_type}' experiences the steepest fragmentation.",
            f"Average interruption rate is {req.interruption_rate:.2f}/hr paired with {req.switch_rate:.2f} context switches/hr.",
            f"Unsupervised Isolation Forest flagged {req.anomaly_count} anomalous sessions exhibiting atypical duration or switching spikes.",
        ],
        "recommended_interventions": [
            f"Introduce a daily 2-hour asynchronous 'No-Meeting / Mute-Notifications' block targeting {req.lowest_task_type} workflows.",
            "Batch PR reviews and Slack triage into fixed 30-minute windows to lower context-switch overhead.",
            "Review anomalous late-night or >3-hour marathon sessions to prevent sprint fatigue.",
        ],
    }

_DEMO_CACHE = None


@app.post("/api/process-dataset")
async def process_dataset(
    source_mode: str = "demo",
    persist_to_db: bool = True,
    file: Optional[UploadFile] = File(None),
):
    global _DEMO_CACHE

    if source_mode == "demo" and _DEMO_CACHE is not None:
        return _DEMO_CACHE

    if source_mode == "upload":
        if file is None:
            raise HTTPException(status_code=400, detail="CSV file required when source_mode='upload'.")
        content = await file.read()
        try:
            raw_df = pd.read_csv(io.BytesIO(content))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}")
    else:
        raw_df = generate_demo_data(seed=42)

    try:
        clean_df, quality = prepare_data(raw_df)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    enriched = engineer_features(clean_df)
    X_all = enriched[ai_engine.feature_cols]
    enriched["predicted_state"] = ai_engine.hgb_clf.predict(X_all)
    enriched["is_anomaly"] = (ai_engine.anomaly_detector.predict(X_all) == -1).astype(int)
    enriched["anomaly_score"] = np.round(-ai_engine.anomaly_detector.decision_function(X_all), 3)

    if persist_to_db:
        try:
            save_df = enriched.copy()
            save_df["start_time"] = save_df["start_time"].astype(str)
            save_df["source_tag"] = source_mode
            if "session_id" not in save_df.columns:
                save_df["session_id"] = [f"{source_mode}_{i}" for i in range(len(save_df))]

            cols = [
                "session_id", "developer_id", "team", "task_type", "start_time",
                "duration_minutes", "focus_minutes", "interruptions", "context_switches",
                "flow_score", "cognitive_load_index", "predicted_state",
                "is_anomaly", "anomaly_score", "source_tag",
            ]
            with sqlite3.connect(DB_PATH, timeout=10) as conn:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("DELETE FROM sessions WHERE source_tag = ?", (source_mode,))
                save_df[cols].to_sql("sessions", conn, if_exists="append", index=False)
        except Exception:
            # Do not block UI rendering if OneDrive briefly locks cognistream.db
            pass

    if source_mode == "upload" and len(enriched) >= 50:
        ai_engine.train_models(clean_df)

    enriched["start_time"] = enriched["start_time"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    result = {
        "quality": quality,
        "model_metrics": ai_engine.metrics,
        "records": enriched.to_dict(orient="records"),
    }

    if source_mode == "demo":
        _DEMO_CACHE = result

    return result
