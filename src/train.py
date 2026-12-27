from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from config import (
    BINARY_TARGET_COL,
    CATEGORICAL_COLS,
    DATA_SAMPLE_PARQUET,
    MODEL_DIR,
    NUMERIC_COLS,
    RANDOM_STATE,
    TARGET_COL,
)
from features import add_basic_features, normalize_target


def main(input_parquet: Path = DATA_SAMPLE_PARQUET, model_name: str = "ctu13_xgb_250k.joblib") -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    cols_to_read = ["Time", "Protocol", "Length", TARGET_COL]
    df = pd.read_parquet(input_parquet, columns=cols_to_read)

    y = normalize_target(df, TARGET_COL).to_numpy()
    X_df = add_basic_features(df)[NUMERIC_COLS + CATEGORICAL_COLS]

    X_train, X_test, y_train, y_test = train_test_split(
        X_df,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    pos_count = int((y_train == 1).sum())
    neg_count = int((y_train == 0).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
        ],
        remainder="drop",
    )

    clf = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        eval_metric="aucpr",
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    pipe = Pipeline([
        ("prep", preprocessor),
        ("model", clf),
    ])

    pipe.fit(X_train, y_train)

    y_prob = pipe.predict_proba(X_test)[:, 1]
    pr_auc = average_precision_score(y_test, y_prob)
    roc_auc = roc_auc_score(y_test, y_prob)

    print(f"Train rows: {len(X_train):,} | Test rows: {len(X_test):,} | Positives in test: {int(y_test.sum())}")
    print(f"scale_pos_weight: {scale_pos_weight:.2f}")
    print(f"PR-AUC  (AP): {pr_auc:.4f}")
    print(f"ROC-AUC     : {roc_auc:.4f}")

    for thresh in (0.5, 0.8):
        y_pred = (y_prob >= thresh).astype(int)
        print(f"\n--- Threshold {thresh:.2f} ---")
        print("Confusion Matrix [TN FP; FN TP]:")
        print(confusion_matrix(y_test, y_pred))
        print(classification_report(y_test, y_pred, digits=4, zero_division=0))

    out_path = MODEL_DIR / model_name
    joblib.dump({"pipeline": pipe, "features": NUMERIC_COLS + CATEGORICAL_COLS}, out_path)
    print(f"\nSaved model artifact to: {out_path}")


if __name__ == "__main__":
    main()
