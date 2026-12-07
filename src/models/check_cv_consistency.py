
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

results = pd.read_csv(
    ROOT / "outputs" / "cross_validation_results.csv"
)

best_results = results[
    results["rank_test_score"] == 1
][["model", "params", "mean_test_score", "std_test_score"]]

print("\n========== BEST MODEL CV CONSISTENCY ==========")

for _, row in best_results.iterrows():
    print(f"\nModel: {row['model']}")
    print("Parameters:", row["params"])
    print("Mean CV F1:", round(row["mean_test_score"], 4))
    print("CV F1 standard deviation:", round(row["std_test_score"], 4))
