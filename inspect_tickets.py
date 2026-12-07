
import pandas as pd

tickets = pd.read_csv("data/raw/tickets.csv")
examples = pd.read_csv("data/raw/few_shot_examples.csv")

print("=" * 60)
print("TICKETS DATASET")
print("=" * 60)
print("Shape:", tickets.shape)
print("Columns:", tickets.columns.tolist())
print("\nFirst 5 tickets:")
print(tickets.head().to_string(index=False))

print("\nTicket category counts:")
print(tickets["true_category"].value_counts(dropna=False))

print("\n" + "=" * 60)
print("FEW-SHOT EXAMPLES")
print("=" * 60)
print("Shape:", examples.shape)
print("Columns:", examples.columns.tolist())
print("\nAll 13 examples:")
print(examples.to_string(index=False))
