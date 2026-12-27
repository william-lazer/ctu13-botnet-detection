from pathlib import Path

import duckdb

sample_path = Path("data/processed/samples/botnet_dev_250k.parquet")
full_path = Path("data/processed/botnet_df.parquet")

con = duckdb.connect()

print("Full rows:", f"{con.execute(f'SELECT COUNT(*) FROM read_parquet({full_path.as_posix()!r})').fetchone()[0]:,}")
print("Sample rows:", f"{con.execute(f'SELECT COUNT(*) FROM read_parquet({sample_path.as_posix()!r})').fetchone()[0]:,}")

schema_df = con.execute(f"DESCRIBE SELECT * FROM read_parquet({sample_path.as_posix()!r})").fetchdf()
print("\n--- Columns ---")
print(schema_df[["column_name", "column_type"]].to_string(index=False))

cols = schema_df["column_name"].tolist()
label_col = next((c for c in cols if c.lower() == "label"), None)

if label_col:
    counts = con.execute(
        f'SELECT "{label_col}" AS label, COUNT(*) AS cnt '
        f"FROM read_parquet({sample_path.as_posix()!r}) "
        f"GROUP BY 1 ORDER BY cnt DESC"
    ).fetchdf()
    print(f"\n--- {label_col} Distribution (250k sample) ---")
    print(counts.to_string(index=False))
else:
    print("\nNo exact 'Label' column found.")
