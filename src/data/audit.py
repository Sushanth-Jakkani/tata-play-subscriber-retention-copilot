
import pandas as pd

# Load subscriber dataset
df = pd.read_csv("data/raw/subscribers.csv")

# 1. Display first five rows
print("\nFIRST FIVE ROWS")
print(df.head())

# 2. Dataset dimensions
print("\nDATASET SHAPE")
print(df.shape)

# 3. Column data types
print("\nDATA TYPES")
print(df.dtypes)

# 4. Missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# 5. Missing value percentages
print("\nMISSING VALUE PERCENTAGES")
print(df.isnull().mean() * 100)

# 6. Duplicate records
print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

# 7. Unique subscribers
print("\nUNIQUE SUBSCRIBERS")
print(df["subscriber_id"].nunique())
