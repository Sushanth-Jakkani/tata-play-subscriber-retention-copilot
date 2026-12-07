
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = ROOT / "data" / "clean" / "modeling_data.csv"
OUTPUT_DIR = ROOT / "outputs" / "splits"


def create_splits():
    df = pd.read_csv(INPUT_PATH)

    # First, reserve 20% as the final test set
    train_val_idx, test_idx = train_test_split(
        df.index,
        test_size=0.20,
        stratify=df["churned"],
        random_state=42
    )

    # Split the remaining 80% into train and validation
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=0.25,
        stratify=df.loc[train_val_idx, "churned"],
        random_state=42
    )

    train = df.loc[train_idx].copy()
    validation = df.loc[val_idx].copy()
    test = df.loc[test_idx].copy()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train.to_csv(OUTPUT_DIR / "train.csv", index=False)
    validation.to_csv(OUTPUT_DIR / "validation.csv", index=False)
    test.to_csv(OUTPUT_DIR / "test.csv", index=False)

    print("DATA SPLIT COMPLETED")
    print("--------------------")

    for name, data in [
        ("Train", train),
        ("Validation", validation),
        ("Test", test)
    ]:
        print(
            f"{name}: rows={len(data)}, "
            f"churners={data['churned'].sum()}, "
            f"churn_rate={data['churned'].mean():.2%}"
        )

    print("\nSaved split files to:", OUTPUT_DIR)


if __name__ == "__main__":
    create_splits()
