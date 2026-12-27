from pathlib import Path

import duckdb

sample_path = Path("data/processed/samples/botnet_dev_250k.parquet")
con = duckdb.connect()

print("--- Traffic Distribution (250k sample) ---")
print(con.execute(f"""
    SELECT Traffic, COUNT(*) AS cnt, ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 4) AS pct
    FROM read_parquet('{sample_path.as_posix()}')
    GROUP BY 1
    ORDER BY cnt DESC
""").fetchdf().to_string(index=False))

print("\n--- Null Counts ---")
print(con.execute(f"""
    SELECT
        COUNT(*) AS total_rows,
        COUNT(*) - COUNT(Time) AS null_time,
        COUNT(*) - COUNT(Source) AS null_src,
        COUNT(*) - COUNT(Destination) AS null_dst,
        COUNT(*) - COUNT(Protocol) AS null_proto,
        COUNT(*) - COUNT(Length) AS null_len,
        COUNT(*) - COUNT(Info) AS null_info,
        COUNT(*) - COUNT(Traffic) AS null_traffic
    FROM read_parquet('{sample_path.as_posix()}')
""").fetchdf().to_string(index=False))

print("\n--- Sample Rows ---")
print(con.execute(f"""
    SELECT Time, Source, Destination, Protocol, Length, Traffic, LEFT(Info, 80) AS Info_preview
    FROM read_parquet('{sample_path.as_posix()}')
    LIMIT 10
""").fetchdf().to_string(index=False))
