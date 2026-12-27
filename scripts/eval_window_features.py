import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.config import DATA_SAMPLE_PARQUET, RANDOM_STATE, TARGET_COL
from src.evaluate import best_f1_threshold, summarize_thresholds
from src.features import add_basic_features, normalize_target


def build_train_only_src_stats(train_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    stats = (
        train_df.groupby("Source", observed=True)
        .agg(
            src_pkt_cnt=("Length", "count"),
            src_mean_len=("Length", "mean"),
            src_std_len=("Length", "std"),
            src_unique_dst=("Destination", "nunique"),
        )
    )
    stats["src_std_len"] = stats["src_std_len"].fillna(0.0)
    defaults = {
        "src_pkt_cnt": 0.0,
        "src_mean_len": float(train_df["Length"].mean()),
        "src_std_len": 0.0,
        "src_unique_dst": 0.0,
    }
    return stats, defaults


def apply_src_stats(df: pd.DataFrame, stats: pd.DataFrame, defaults: dict) -> pd.DataFrame:
    out = df.copy()
    joined = out[["Source"]].join(stats, on="Source")
    for col, fallback in defaults.items():
        out[col] = pd.to_numeric(joined[col], errors="coerce").fillna(fallback)
    return out


def main() -> None:
    df = pd.read_parquet(DATA_SAMPLE_PARQUET)
    y = normalize_target(df, TARGET_COL).to_numpy()
    base = add_basic_features(df)

    idx_train, idx_test = train_test_split(
        np.arange(len(base)),
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    train_base = base.iloc[idx_train].reset_index(drop=True)
    test_base = base.iloc[idx_test].reset_index(drop=True)
    y_train, y_test = y[idx_train], y[idx_test]

    stats, defaults = build_train_only_src_stats(train_base)
    X_train_full = apply_src_stats(train_base, stats, defaults)
    X_test_full = apply_src_stats(test_base, stats, defaults)

    num_cols = [
        "Time",
        "Length",
        "log_length",
        "src_pkt_cnt",
        "src_mean_len",
        "src_std_len",
        "src_unique_dst",
    ]
    cat_cols = ["Protocol"]

    spw = int((y_train == 0).sum()) / max(int((y_train == 1).sum()), 1)
    prep = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
    clf = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        eval_metric="aucpr",
        scale_pos_weight=spw,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    pipe = Pipeline([("prep", prep), ("model", clf)])
    pipe.fit(X_train_full[num_cols + cat_cols], y_train)

    y_prob = pipe.predict_proba(X_test_full[num_cols + cat_cols])[:, 1]
    print("=== Train-Only Source Stats (Stratified Split) ===")
    summarize_thresholds(y_test, y_prob)
    t_best, f1_best = best_f1_threshold(y_test, y_prob)
    print(f"\nBest F1 threshold: {t_best:.4f} (F1={f1_best:.4f})")


if __name__ == "__main__":
    main()
