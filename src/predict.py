import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.config import DATA_SAMPLE_PARQUET, MODEL_DIR
from src.features import add_basic_features


def main() -> None:
    parser = argparse.ArgumentParser(description="Score CTU-13 Parquet packets with trained pipeline.")
    parser.add_argument("--input", type=Path, default=DATA_SAMPLE_PARQUET)
    parser.add_argument("--model", type=Path, default=MODEL_DIR / "ctu13_xgb_250k.joblib")
    parser.add_argument("--output", type=Path, default=Path("data/processed/predictions_sample.parquet"))
    parser.add_argument("--threshold", type=float, default=0.80)
    args = parser.parse_args()

    artifact = joblib.load(args.model)
    pipe = artifact["pipeline"]
    features = artifact["features"]

    df = pd.read_parquet(args.input)
    feat_df = add_basic_features(df)
    probs = pipe.predict_proba(feat_df[features])[:, 1]

    out = pd.DataFrame({
        "Time": df["Time"],
        "Source": df["Source"],
        "Destination": df["Destination"],
        "Protocol": df["Protocol"],
        "botnet_prob": probs,
        "pred_botnet": (probs >= args.threshold).astype(int),
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.output, compression="zstd", index=False)
    print(f"Wrote {len(out):,} scored rows to {args.output} (flagged={(out['pred_botnet'] == 1).sum():,})")


if __name__ == "__main__":
    main()
