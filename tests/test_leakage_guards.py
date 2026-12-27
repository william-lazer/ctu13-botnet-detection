import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupShuffleSplit


def assert_host_disjoint(train_hosts, test_hosts) -> None:
    overlap = set(train_hosts).intersection(set(test_hosts))
    if overlap:
        raise AssertionError(f"Host leakage detected across split: {sorted(overlap)}")


def safe_pr_auc(y_true, y_score) -> float | None:
    y_arr = np.asarray(y_true)
    if y_arr.sum() == 0:
        return None
    return float(average_precision_score(y_arr, y_score))


def test_group_shuffle_split_keeps_hosts_disjoint():
    df = pd.DataFrame(
        {
            "Source": [
                "10.0.0.1", "10.0.0.1", "10.0.0.2", "10.0.0.2",
                "10.0.0.3", "10.0.0.3", "10.0.0.4", "10.0.0.4",
                "10.0.0.5", "10.0.0.5", "10.0.0.6", "10.0.0.6",
            ],
            "Length": [64, 128, 512, 256, 60, 60, 1400, 1200, 90, 100, 300, 320],
            "Botnet": [1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0],
        }
    )

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.34, random_state=42)
    train_idx, test_idx = next(splitter.split(df, df["Botnet"], groups=df["Source"]))

    train_hosts = df.iloc[train_idx]["Source"]
    test_hosts = df.iloc[test_idx]["Source"]

    assert_host_disjoint(train_hosts, test_hosts)
    assert len(train_idx) > 0 and len(test_idx) > 0


def test_assert_host_disjoint_flags_overlapping_hosts():
    train_hosts = ["10.0.0.1", "10.0.0.2"]
    test_hosts = ["10.0.0.2", "10.0.0.3"]

    with pytest.raises(AssertionError, match="10.0.0.2"):
        assert_host_disjoint(train_hosts, test_hosts)


def test_zero_positive_test_fold_returns_none_instead_of_nan():
    y_test = np.array([0, 0, 0, 0, 0])
    y_score = np.array([0.05, 0.12, 0.40, 0.02, 0.19])

    assert y_test.sum() == 0
    assert safe_pr_auc(y_test, y_score) is None
