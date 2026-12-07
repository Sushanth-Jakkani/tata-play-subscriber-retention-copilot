
import sqlite3
import pandas as pd
from pathlib import Path

# Connect to database
conn = sqlite3.connect("data/tataplay.db")

# Read SQL file
sql_text = Path("sql/queries.sql").read_text(encoding="utf-8")

# Split the four SQL queries
queries = [
    query.strip()
    for query in sql_text.split(";")
    if query.strip()
]

# Prepare output file
output_file = Path("outputs/sql_query_results.txt")
output_file.parent.mkdir(exist_ok=True)

try:
    with open(output_file, "w", encoding="utf-8") as f:

        for i, query in enumerate(queries, start=1):
            result = pd.read_sql_query(query, conn)

            # Build complete output
            lines = [
                f"\n{'=' * 25} QUERY {i} {'=' * 25}",
                result.to_string(index=False)
            ]

            if i == 1:
                lines.append("\nQ1: Revenue by plan")

            elif i == 2:
                lines.append(
                    f"\nSubscribers without successful recharge: {len(result)}"
                )
                lines.append(
                    "With zero tenure: "
                    f"{(result['tenure_months'] == 0).sum()}"
                )

            elif i == 3:
                lines.append("\nNumber of rank-1 subscribers per city:")
                lines.append(
                    result[result["rank_position"] == 1]
                    .groupby("city")
                    .size()
                    .to_string()
                )

                lines.append("\nKolkata top four:")
                lines.append(
                    result[result["city"] == "Kolkata"]
                    .head(4)
                    .to_string(index=False)
                )

            elif i == 4:
                lines.append("\nFinal running total:")
                lines.append(str(result["running_total"].iloc[-1]))

            # Write to file and terminal
            output = "\n".join(lines)
            print(output)
            f.write(output + "\n")

finally:
    conn.close()

print(f"\nComplete results saved to: {output_file}")
