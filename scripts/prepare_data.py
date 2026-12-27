from pathlib import Path

import duckdb

raw_csv = Path("data/raw/botnet_df.csv")
full_parquet = Path("data/processed/botnet_df.parquet")
sample_parquet = Path("data/processed/samples/botnet_dev_250k.parquet")

full_parquet.parent.mkdir(parents=True, exist_ok=True)
sample_parquet.parent.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()

print("--- Schema Preview ---")
schema_df = con.execute(
    f"DESCRIBE SELECT * FROM read_csv_auto('{raw_csv.as_posix()}', sample_size=50000)"
).fetchdf()
print(schema_df.to_string(index=False))

print("\n--- Converting to ZSTD Parquet ---")
con.execute(f"""
    COPY (
        SELECT *
        FROM read_csv_auto('{raw_csv.as_posix()}', sample_size=100000, ignore_errors=true)
    )
    TO '{full_parquet.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
""")

print("--- Creating 250k dev sample ---")
con.execute(f"""
    COPY (
        SELECT *
        FROM read_parquet('{full_parquet.as_posix()}')
        USING SAMPLE 250000 ROWS
    )
    TO '{sample_parquet.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
""")

total_rows = con.execute(
    f"SELECT COUNT(*) FROM read_parquet('{full_parquet.as_posix()}')"
).fetchone()[0]
print(f"\nDone. Full Parquet rows: {total_rows:,}")
