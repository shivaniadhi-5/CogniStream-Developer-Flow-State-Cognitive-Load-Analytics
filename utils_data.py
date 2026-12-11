from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "start_time",
    "developer_id",
    "team",
    "task_type",
    "duration_minutes",
    "focus_minutes",
    "interruptions",
    "context_switches",
]

TEXT_COLUMNS = ["developer_id", "team", "task_type"]

NUMERIC_COLUMNS = [
    "duration_minutes",
    "focus_minutes",
    "interruptions",
    "context_switches",
]

MIN_SESSIONS = 10
MIN_DEVELOPERS = 3


def generate_demo_data(seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic work sessions for demonstration.

    The constructed relationships are intentional: morning sessions and
    some task types have different simulated interruption patterns.
    These are not observations about real developers.
    """
    rng = np.random.default_rng(seed)

    developers = [f"DEV-{i:03d}" for i in range(1, 37)]
    teams = ["Atlas", "Nova", "Orion", "Pulse"]
    tasks = [
        "Feature development",
        "Bug fixing",
        "Code review",
        "Research",
        "Testing",
    ]

    team_lookup = {
        developer: teams[index % len(teams)]
        for index, developer in enumerate(developers)
    }

    days = pd.date_range(
        "2026-10-12",
        "2026-11-11",
        freq="D",
        tz="UTC",
    )

    rows = []

    for day in days:
        if day.dayofweek >= 5:
            continue

        active_developers = rng.choice(
            developers,
            size=int(rng.integers(22, 32)),
            replace=False,
        )

        for developer in active_developers:
            number_of_sessions = int(rng.integers(2, 5))

            # Sessions start in separate two-hour blocks. The maximum
            # simulated duration is below two hours, avoiding overlaps
            # for the same developer on the same day.
            start_hours = sorted(
                rng.choice(
                    [9, 11, 14, 16],
                    size=number_of_sessions,
                    replace=False,
                ).tolist()
            )

            for hour in start_hours:
                duration = int(rng.integers(45, 106))
                hours = duration / 60.0

                task = str(
                    rng.choice(
                        tasks,
                        p=[0.38, 0.20, 0.16, 0.12, 0.14],
                    )
                )

                interruption_rate = 1.2 if hour < 12 else 1.9
                switch_rate = (
                    2.3 if task == "Feature development" else 3.1
                )

                interruptions = int(
                    rng.poisson(interruption_rate * hours)
                )
                context_switches = int(
                    rng.poisson(switch_rate * hours)
                )

                baseline_focus = rng.uniform(0.68, 0.94)
                focus_share = np.clip(
                    baseline_focus
                    - 0.025 * interruptions
                    - 0.012 * context_switches,
                    0.20,
                    0.98,
                )

                rows.append(
                    {
                        "start_time": (
                            day + pd.Timedelta(hours=int(hour), unit="h")
                        ).isoformat(),
                        "developer_id": str(developer),
                        "team": team_lookup[developer],
                        "task_type": task,
                        "duration_minutes": duration,
                        "focus_minutes": round(
                            duration * float(focus_share), 1
                        ),
                        "interruptions": interruptions,
                        "context_switches": context_switches,
                    }
                )

    return pd.DataFrame(rows, columns=REQUIRED_COLUMNS)


def calculate_score(df: pd.DataFrame) -> pd.Series:
    """
    Calculate an illustrative 0–100 session score.

    The thresholds and weights are design assumptions, not validated
    psychological measures.
    """
    hours = df["duration_minutes"] / 60.0
    focus_share = df["focus_minutes"] / df["duration_minutes"]
    interruption_rate = df["interruptions"] / hours
    switch_rate = df["context_switches"] / hours

    interruption_component = (
        1 - interruption_rate / 4.0
    ).clip(lower=0, upper=1)

    switch_component = (
        1 - switch_rate / 8.0
    ).clip(lower=0, upper=1)

    return (
        50 * focus_share
        + 25 * interruption_component
        + 25 * switch_component
    ).clip(lower=0, upper=100)


def prepare_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Validate, clean, deduplicate, and score work-session records."""
    missing = sorted(set(REQUIRED_COLUMNS) - set(raw.columns))

    if missing:
        raise ValueError(
            "Missing required columns: " + ", ".join(missing)
        )

    df = raw[REQUIRED_COLUMNS].copy()
    input_rows = len(df)

    # UTC offsets are respected. Timestamps without an offset are
    # interpreted as UTC.
    df["start_time"] = pd.to_datetime(
        df["start_time"],
        errors="coerce",
        utc=True,
        format="mixed",
    )

    for column in TEXT_COLUMNS:
        df[column] = df[column].astype("string").str.strip()

    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
        df.loc[~np.isfinite(df[column]), column] = np.nan

    valid = df["start_time"].notna()

    for column in TEXT_COLUMNS:
        valid &= df[column].notna() & df[column].ne("")

    valid &= df[NUMERIC_COLUMNS].notna().all(axis=1)
    valid &= df["duration_minutes"].between(1, 720)
    valid &= df["focus_minutes"].between(
        0, df["duration_minutes"]
    )
    valid &= df["interruptions"].ge(0)
    valid &= df["context_switches"].ge(0)

    for column in ["interruptions", "context_switches"]:
        valid &= df[column].mod(1).eq(0)

    invalid_rows = int((~valid).sum())
    df = df.loc[valid].copy()

    before_deduplication = len(df)
    df = df.drop_duplicates()
    duplicate_rows = before_deduplication - len(df)

    if df.empty:
        raise ValueError(
            "No valid sessions remain. Check the CSV fields and values."
        )

    df["focus_share"] = (
        df["focus_minutes"] / df["duration_minutes"]
    )

    hours = df["duration_minutes"] / 60.0

    df["interruptions_per_hour"] = df["interruptions"] / hours
    df["switches_per_hour"] = df["context_switches"] / hours
    df["flow_score"] = calculate_score(df)

    quality = {
        "input_rows": input_rows,
        "invalid_rows": invalid_rows,
        "duplicate_rows": duplicate_rows,
        "valid_rows": len(df),
    }

    return df, quality


def summarize(
    df: pd.DataFrame,
    group_columns: list[str],
) -> pd.DataFrame:
    """
    Aggregate sessions and suppress groups below the display threshold.

    This is a basic safeguard, not a guarantee of anonymity.
    """
    summary = (
        df.groupby(group_columns, dropna=False)
        .agg(
            sessions=("flow_score", "size"),
            contributors=("developer_id", "nunique"),
            average_score=("flow_score", "mean"),
            duration_minutes=("duration_minutes", "sum"),
            focus_minutes=("focus_minutes", "sum"),
            interruptions=("interruptions", "sum"),
            context_switches=("context_switches", "sum"),
        )
        .reset_index()
    )

    summary = summary[
        (summary["sessions"] >= MIN_SESSIONS)
        & (summary["contributors"] >= MIN_DEVELOPERS)
    ].copy()

    if summary.empty:
        return summary

    total_hours = summary["duration_minutes"] / 60.0

    summary["focus_share_pct"] = (
        100
        * summary["focus_minutes"]
        / summary["duration_minutes"]
    )

    summary["interruptions_per_hour"] = (
        summary["interruptions"] / total_hours
    )

    summary["switches_per_hour"] = (
        summary["context_switches"] / total_hours
    )

    return summary
