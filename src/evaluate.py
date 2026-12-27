import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)


def summarize_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: tuple[float, ...] = (0.5, 0.7, 0.8, 0.9, 0.95),
) -> None:
    print(f"PR-AUC  (AP): {average_precision_score(y_true, y_prob):.4f}")
    print(f"ROC-AUC     : {roc_auc_score(y_true, y_prob):.4f}")
    print("thresh |   TP  |   FP  |   FN  |  Prec  |  Rec   |   F1")
    print("-" * 62)
    for t in thresholds:
        pred = (y_prob >= t).astype(int)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        print(f"{t:6.2f} | {tp:5d} | {fp:5d} | {fn:5d} | {prec:6.4f} | {rec:6.4f} | {f1:6.4f}")


def best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    prec, rec, thresh = precision_recall_curve(y_true, y_prob)
    f1 = np.where((prec + rec) > 0, 2 * prec * rec / (prec + rec), 0.0)
    idx = int(np.argmax(f1[:-1])) if len(thresh) else 0
    return float(thresh[idx]) if len(thresh) else 0.5, float(f1[idx]) if len(f1) else 0.0


def assert_host_disjoint(train_hosts, test_hosts) -> None:
    """Raise AssertionError if any host identifier appears in both splits."""
    overlap = set(train_hosts).intersection(set(test_hosts))
    if overlap:
        raise AssertionError(f"Host leakage detected across split: {sorted(overlap)}")


def safe_pr_auc(y_true, y_score) -> float | None:
    """Compute PR-AUC, returning None when a fold has zero positive labels."""
    y_arr = np.asarray(y_true)
    if y_arr.sum() == 0:
        return None
    return float(average_precision_score(y_arr, y_score))


def assert_host_disjoint(train_hosts, test_hosts) -> None:
    """Raise AssertionError if any host identifier appears in both splits."""
    overlap = set(train_hosts).intersection(set(test_hosts))
    if overlap:
        raise AssertionError(f"Host leakage detected across split: {sorted(overlap)}")


def safe_pr_auc(y_true, y_score) -> float | None:
    """Compute PR-AUC, returning None when a fold has zero positive labels."""
    y_arr = np.asarray(y_true)
    if y_arr.sum() == 0:
        return None
    return float(average_precision_score(y_arr, y_score))
