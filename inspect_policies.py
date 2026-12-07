
from pathlib import Path
import pandas as pd

policy_dir = Path("data/policies")

print("POLICY DOCUMENTS")
print("=" * 60)

for file in sorted(policy_dir.glob("*.txt")):
    content = file.read_text(encoding="utf-8")
    print(f"\nFILE: {file.name}")
    print("Characters:", len(content))
    print("-" * 60)
    print(content[:500])

print("\nPOLICY EVALUATION DATASET")
print("=" * 60)

df = pd.read_csv("data/raw/policy_eval.csv")

print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.to_string(index=False))
