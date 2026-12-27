import numpy as np
import pandas as pd


def normalize_target(df: pd.DataFrame, target_col: str = "Traffic") -> pd.Series:
    """Map Traffic labels to binary botnet indicator (1=Botnet, 0=Normal)."""
    cleaned = df[target_col].fillna("").astype(str).str.strip().str.lower()
    return (cleaned == "botnet").astype(np.int8)


def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add safe, leakage-free transforms for packet-level CTU-13 data."""
    out = df.copy()
    out["Time"] = pd.to_numeric(out["Time"], errors="coerce").fillna(0.0)
    out["Length"] = pd.to_numeric(out["Length"], errors="coerce").fillna(0.0)
    out["log_length"] = np.log1p(np.clip(out["Length"], a_min=0.0, a_max=None))
    out["Protocol"] = (
        out["Protocol"].fillna("UNKNOWN").astype(str).str.strip().str.upper()
    )
    return out
