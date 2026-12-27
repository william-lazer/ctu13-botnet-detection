import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.config import DATA_SAMPLE_PARQUET, RANDOM_STATE
from src.evaluate import assert_host_disjoint, safe_pr_auc
from src.features import add_basic_features, normalize_target
from xgboost import XGBClassifier

df = pd.read_parquet(DATA_SAMPLE_PARQUET)
df = add_basic_features(df)
y = normalize_target(df)

feature_cols = ["Time", "Length", "log_length", "Protocol"]
X = df[feature_cols]

# 1. Stratified baseline (reference only; prone to host memorization)
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# 2. Host-disjoint split via Source IP
groups = df["Source"]
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
train_idx, test_idx = next(splitter.split(X, y, groups=groups))

assert_host_disjoint(groups.iloc[train_idx], groups.iloc[test_idx])

X_grp_tr, X_grp_te = X.iloc[train_idx], X.iloc[test_idx]
y_grp_tr, y_grp_te = y.iloc[train_idx], y.iloc[test_idx]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), ["Time", "Length", "log_length"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["Protocol"]),
    ]
)

pos_count = int((y_grp_tr == 1).sum())
neg_count = int((y_grp_tr == 0).sum())
scale_pos_weight = (neg_count / pos_count) if pos_count > 0 else 1.0

model = Pipeline(
    steps=[
        ("prep", preprocessor),
        (
            "clf",
            XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    ]
)

model.fit(X_grp_tr, y_grp_tr)
probs = model.predict_proba(X_grp_te)[:, 1]

pr_auc = safe_pr_auc(y_grp_te, probs)
roc_auc = (
    float(roc_auc_score(y_grp_te, probs))
    if len(np.unique(y_grp_te)) > 1
    else None
)

print(f"Host-disjoint train/test rows: {len(train_idx)} / {len(test_idx)}")
print(f"Host-disjoint positive test labels: {int(y_grp_te.sum())}")
print(f"Host-disjoint PR-AUC: {pr_auc:.4f}" if pr_auc is not None else "Host-disjoint PR-AUC: N/A (zero positives)")
print(f"Host-disjoint ROC-AUC: {roc_auc:.4f}" if roc_auc is not None else "Host-disjoint ROC-AUC: N/A (single class)")
