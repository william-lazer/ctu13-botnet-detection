import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.config import DATA_SAMPLE_PARQUET, RANDOM_STATE, TARGET_COL
from src.features import add_basic_features, normalize_target

df = pd.read_parquet(DATA_SAMPLE_PARQUET)
y = normalize_target(df, TARGET_COL).to_numpy()
base = add_basic_features(df)

idx_tr, idx_te = train_test_split(np.arange(len(base)), test_size=0.2, stratify=y, random_state=RANDOM_STATE)
tr_src = set(base.iloc[idx_tr]["Source"])
te_bot_src = set(base.iloc[idx_te][y[idx_te] == 1]["Source"])
print(f"Test botnet unique Source IPs: {len(te_bot_src)} | Seen in train: {len(te_bot_src & tr_src)}")

# Disjoint-host split: test on Source IPs never seen during training
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
tr_g, te_g = next(gss.split(base, y, groups=base["Source"]))
print(f"Group split -> Test rows: {len(te_g):,} | Test positives: {int(y[te_g].sum())}")

num_cols = ["Time", "Length", "log_length"]
cat_cols = ["Protocol"]
prep = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])
spw = int((y[tr_g] == 0).sum()) / max(int((y[tr_g] == 1).sum()), 1)
pipe = Pipeline([
    ("prep", prep),
    ("model", XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8, tree_method="hist",
        eval_metric="aucpr", scale_pos_weight=spw, random_state=RANDOM_STATE, n_jobs=-1,
    )),
])
pipe.fit(base.iloc[tr_g][num_cols + cat_cols], y[tr_g])
prob = pipe.predict_proba(base.iloc[te_g][num_cols + cat_cols])[:, 1]
print(f"Disjoint-host (packet-only) -> PR-AUC: {average_precision_score(y[te_g], prob):.4f} | ROC-AUC: {roc_auc_score(y[te_g], prob):.4f}")
