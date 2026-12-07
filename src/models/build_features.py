
from pathlib import Path
import pandas as pd

# Project paths
ROOT = Path(__file__).resolve().parents[2]

SUBSCRIBERS_PATH = ROOT / "data" / "clean" / "subscribers.csv"
RECHARGES_PATH = ROOT / "data" / "clean" / "recharges.csv"
OUTPUT_PATH = ROOT / "data" / "clean" / "modeling_data.csv"

# Reference date and six-month feature window
CUTOFF_DATE = pd.Timestamp("2026-03-31")
WINDOW_START = pd.Timestamp("2025-10-01")


def build_features():
    subscribers = pd.read_csv(SUBSCRIBERS_PATH)
    recharges = pd.read_csv(RECHARGES_PATH)

    # Convert recharge dates to datetime
    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"], errors="coerce"
    )

    # Only use recharge information available by the cutoff date
    available = recharges[
        recharges["recharge_date"] <= CUTOFF_DATE
    ].copy()

    # Count successful and failed recharges in the six-month window
    six_months = available[
        available["recharge_date"] >= WINDOW_START
    ].copy()

    six_months["is_success"] = (
        six_months["status"].str.lower() == "success"
    )
    six_months["is_failed"] = (
        six_months["status"].str.lower() == "failed"
    )

    counts = (
        six_months.groupby("subscriber_id")
        .agg(
            n_success_6m=("is_success", "sum"),
            n_failed_6m=("is_failed", "sum")
        )
        .reset_index()
    )

    # Last successful recharge before or on the cutoff date
    successful = available[
        available["status"].str.lower() == "success"
    ]

    last_success = (
        successful.groupby("subscriber_id")["recharge_date"]
        .max()
        .reset_index(name="last_success_date")
    )

    # Join recharge features to every subscriber
    df = subscribers.merge(
        counts, on="subscriber_id", how="left"
    )

    df = df.merge(
        last_success, on="subscriber_id", how="left"
    )

    # Subscribers with no recharge rows receive zero counts
    df["n_success_6m"] = df["n_success_6m"].fillna(0).astype(int)
    df["n_failed_6m"] = df["n_failed_6m"].fillna(0).astype(int)

    # Missing recency is preserved when no successful recharge exists
    df["recency_days"] = (
        CUTOFF_DATE - df["last_success_date"]
    ).dt.days

    df.drop(columns=["last_success_date"], inplace=True)

    # Save modelling table
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print("FEATURE ENGINEERING COMPLETED")
    print("--------------------------------")
    print("Shape:", df.shape)
    print("Unique subscribers:", df["subscriber_id"].nunique())
    print("Churn count:", df["churned"].sum())
    print("Churn rate:", round(df["churned"].mean() * 100, 2), "%")
    print("Missing recency:", df["recency_days"].isna().sum())
    print("Missing success counts:", df["n_success_6m"].isna().sum())
    print("Missing failed counts:", df["n_failed_6m"].isna().sum())
    print("Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    build_features()
