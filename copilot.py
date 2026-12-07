
from pathlib import Path
from datetime import datetime
from typing import Literal
from collections import Counter
import json
import sqlite3

import joblib
import numpy as np
import pandas as pd

from pydantic import BaseModel, Field, ValidationError

from rag_system import build_vector_database, retrieve
from llm_client import call_llm


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

DB_PATH = ROOT / "data" / "tataplay.db"
MODEL_PATH = ROOT / "outputs" / "churn_model.joblib"
PRIORITY_PATH = ROOT / "outputs" / "retention_priority.csv"
SEGMENTS_PATH = ROOT / "outputs" / "segments.csv"
OUTPUT_PATH = ROOT / "outputs" / "retention_briefs.jsonl"

CUTOFF_DATE = pd.Timestamp("2026-03-31")
WINDOW_START = pd.Timestamp("2025-10-01")

CHURN_THRESHOLD = 0.30
TOP_K = 3

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# --------------------------------------------------
# 2. PYDANTIC OUTPUT SCHEMA
# --------------------------------------------------

class RetentionBrief(BaseModel):
    """Validate a structured retention recommendation."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str = Field(min_length=1)
    policy_source: str = Field(min_length=1)


# --------------------------------------------------
# 3. LOAD PROJECT DATA
# --------------------------------------------------

def load_project_data():
    """Load SQLite tables, saved model, priority list and segments."""

    connection = sqlite3.connect(DB_PATH)

    try:
        subscribers = pd.read_sql_query(
            "SELECT * FROM subscribers", connection
        )

        recharges = pd.read_sql_query(
            "SELECT * FROM recharges", connection
        )
    finally:
        connection.close()

    model = joblib.load(MODEL_PATH)
    priority = pd.read_csv(PRIORITY_PATH)
    segments = pd.read_csv(SEGMENTS_PATH)

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"], errors="coerce"
    )

    return subscribers, recharges, model, priority, segments


# --------------------------------------------------
# 4. BUILD ONE SUBSCRIBER'S MODEL FEATURES
# --------------------------------------------------

def build_feature_row(subscriber, recharges):
    """Reconstruct the exact 16 raw churn-model features."""

    subscriber_id = subscriber["subscriber_id"]

    # Only use recharge records available by the cutoff
    available = recharges[
        recharges["recharge_date"] <= CUTOFF_DATE
    ].copy()

    # Six-month recharge window
    six_months = available[
        (available["subscriber_id"] == subscriber_id)
        & (available["recharge_date"] >= WINDOW_START)
    ].copy()

    statuses = six_months["status"].fillna("").str.lower()

    n_success = int((statuses == "success").sum())
    n_failed = int((statuses == "failed").sum())

    # Last successful recharge before or on cutoff
    successful = available[
        (available["subscriber_id"] == subscriber_id)
        & (available["status"].fillna("").str.lower() == "success")
    ]

    if successful.empty:
        recency_days = np.nan
    else:
        last_success = successful["recharge_date"].max()
        recency_days = (CUTOFF_DATE - last_success).days

    feature_values = {
        "tenure_months": subscriber["tenure_months"],
        "age": subscriber["age"],
        "add_on_count": subscriber["add_on_count"],
        "monthly_recharge_inr": subscriber["monthly_recharge_inr"],
        "hours_watched_per_week": subscriber["hours_watched_per_week"],
        "hd_hours_per_week": subscriber["hd_hours_per_week"],
        "sports_hours_per_week": subscriber["sports_hours_per_week"],
        "channels_watched": subscriber["channels_watched"],
        "support_calls_90d": subscriber["support_calls_90d"],
        "n_success_6m": n_success,
        "n_failed_6m": n_failed,
        "recency_days": recency_days,
        "city": subscriber["city"],
        "plan_id": subscriber["plan_id"],
        "payment_mode": subscriber["payment_mode"],
        "auto_renew": subscriber["auto_renew"]
    }

    return pd.DataFrame(
        [feature_values],
        columns=FEATURES
    ), n_failed


# --------------------------------------------------
# 5. DETERMINE CUSTOMER RISK BAND
# --------------------------------------------------

def get_risk_band(probability):
    """Convert churn probability into a business risk band."""

    if probability >= 0.40:
        return "High"

    if probability >= 0.20:
        return "Medium"

    return "Low"


# --------------------------------------------------
# 6. BUILD RETENTION BRIEF
# --------------------------------------------------

def build_brief(
    subscriber_id,
    subscribers,
    recharges,
    model,
    priority,
    segments,
    collection
):
    """Build and validate a policy-grounded retention brief."""

    # Find subscriber
    matches = subscribers[
        subscribers["subscriber_id"] == subscriber_id
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Expected one subscriber record for {subscriber_id}"
        )

    subscriber = matches.iloc[0]

    # Build raw model features
    feature_row, n_failed = build_feature_row(
        subscriber, recharges
    )

    # Predict churn probability using the saved pipeline
    churn_probability = float(
        model.predict_proba(feature_row)[0, 1]
    )

    # Compare against original priority-list probability
    original = priority[
        priority["subscriber_id"] == subscriber_id
    ]

    if len(original) != 1:
        raise ValueError(
            f"Missing or duplicate priority record: {subscriber_id}"
        )

    original_probability = float(
        original.iloc[0]["churn_probability"]
    )

    if round(churn_probability, 4) != round(
        original_probability, 4
    ):
        raise ValueError(
            f"Churn probability mismatch for {subscriber_id}: "
            f"{churn_probability:.4f} vs "
            f"{original_probability:.4f}"
        )

    risk_band = get_risk_band(churn_probability)

    # Retrieve customer segment
    segment_match = segments[
        segments["subscriber_id"] == subscriber_id
    ]

    if len(segment_match) != 1:
        raise ValueError(
            f"Missing or duplicate segment for {subscriber_id}"
        )

    segment_name = segment_match.iloc[0]["segment_name"]
    tenure_months = int(subscriber["tenure_months"])

    # Retrieve relevant retention policy
    query = (
        f"retention offer for a {risk_band} risk subscriber "
        f"with {tenure_months} months tenure and "
        f"{n_failed} failed recharges"
    )

    policy_chunks = retrieve(
        query, collection, k=TOP_K
    )

    if not policy_chunks:
        raise ValueError("No retention policy chunks retrieved.")

    policy_context = "\n\n".join(
        f'[{item["source"]}]\n{item["text"]}'
        for item in policy_chunks
    )

    valid_sources = {
        item["source"] for item in policy_chunks
    }

    # Exact assignment-style user message
    user_message = (
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {tenure_months}\n"
        f"failed_recharges_6m: {n_failed}\n"
        f"segment: {segment_name}\n\n"
        f"POLICY CONTEXT:\n{policy_context}"
    )

    messages = [
        {
            "role": "system",
            "content": (
                "RETENTION BRIEF. Return exactly one valid JSON "
                "object with these four fields: subscriber_id, "
                "risk_band, recommended_action, policy_source. "
                "Use only the provided policy context. "
                "Do not invent offers or policy rules. "
                "For Medium or Low risk subscribers, recommend "
                "no offer. The policy source must be an actual "
                "filename from the provided policy context. "
                "Do not include Markdown fences."
            )
        },
        {
            "role": "user",
            "content": user_message
        }
    ]

    # Pydantic validation with up to two retries
    validated = None
    last_error = None

    for attempt in range(3):

        response = call_llm(
            messages,
            temperature=0.0,
            max_tokens=300
        )

        try:
            candidate = RetentionBrief.model_validate_json(
                response
            )

            if candidate.subscriber_id != subscriber_id:
                raise ValueError("Subscriber ID does not match.")

            if candidate.risk_band != risk_band:
                raise ValueError("Risk band does not match.")

            if candidate.policy_source not in valid_sources:
                raise ValueError(
                    "Policy source is not one of the retrieved files."
                )

            validated = candidate
            break

        except (ValidationError, ValueError) as error:

            last_error = str(error)

            if attempt == 2:
                break

            messages.append({
                "role": "assistant",
                "content": response
            })

            messages.append({
                "role": "user",
                "content": (
                    f"VALIDATION ERROR: {last_error}\n"
                    "Return a corrected JSON object only. "
                    "Follow the schema and use a retrieved policy "
                    "filename."
                )
            })

    # Return final brief
    if validated is None:
        return {
            "subscriber_id": subscriber_id,
            "risk_band": risk_band,
            "churn_probability": round(churn_probability, 4),
            "tenure_months": tenure_months,
            "failed_recharges_6m": n_failed,
            "segment": segment_name,
            "status": "manual_review",
            "validation_error": last_error
        }

    return {
        **validated.model_dump(),
        "churn_probability": round(churn_probability, 4),
        "tenure_months": tenure_months,
        "failed_recharges_6m": n_failed,
        "segment": segment_name,
        "status": "valid"
    }


# --------------------------------------------------
# 7. RUN THE RETENTION COPILOT
# --------------------------------------------------

def main():
    """Generate retention briefs for the 15 priority subscribers."""

    print("LOADING RETENTION COPILOT DATA...")

    subscribers, recharges, model, priority, segments = (
        load_project_data()
    )

    print("Subscribers:", len(subscribers))
    print("Recharge records:", len(recharges))
    print("Priority subscribers:", len(priority))

    # Initialize policy vector database
    client, collection = build_vector_database()

    briefs = []

    for index, row in priority.iterrows():

        subscriber_id = row["subscriber_id"]

        print(
            f"\nProcessing {index + 1}/{len(priority)}: "
            f"{subscriber_id}"
        )

        brief = build_brief(
            subscriber_id,
            subscribers,
            recharges,
            model,
            priority,
            segments,
            collection
        )

        briefs.append(brief)

        print("Risk band:", brief["risk_band"])
        print("Status:", brief["status"])

        if brief["status"] == "valid":
            print("Action:", brief["recommended_action"])

    # Save JSON Lines output
    OUTPUT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        for brief in briefs:
            file.write(
                json.dumps(brief, ensure_ascii=False) + "\n"
            )

    # Summarize results
    valid_briefs = [
        brief for brief in briefs
        if brief["status"] == "valid"
    ]

    risk_counts = Counter(
        brief["risk_band"] for brief in valid_briefs
    )

    action_counts = Counter(
        brief["recommended_action"]
        for brief in valid_briefs
    )

    print("\n" + "=" * 60)
    print("RETENTION COPILOT RESULTS")
    print("=" * 60)

    print("\nTotal subscribers:", len(briefs))
    print("Valid briefs:", len(valid_briefs))
    print("Manual review:", len(briefs) - len(valid_briefs))

    print("\nRISK BAND COUNTS")
    for risk, count in sorted(risk_counts.items()):
        print(f"{risk}: {count}")

    print("\nRECOMMENDED ACTION COUNTS")
    for action, count in action_counts.items():
        print(f"{action}: {count}")

    print("\nSaved:", OUTPUT_PATH)
    print("\nRETENTION COPILOT COMPLETE!")


if __name__ == "__main__":
    main()
