from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw" / "botnet_df.csv"
DATA_FULL_PARQUET = PROJECT_ROOT / "data" / "processed" / "botnet_df.parquet"
DATA_SAMPLE_PARQUET = PROJECT_ROOT / "data" / "processed" / "samples" / "botnet_dev_250k.parquet"
MODEL_DIR = PROJECT_ROOT / "models"

TARGET_COL = "Traffic"
BINARY_TARGET_COL = "is_botnet"

NUMERIC_COLS = ["Time", "Length", "log_length"]
CATEGORICAL_COLS = ["Protocol"]

RANDOM_STATE = 42
