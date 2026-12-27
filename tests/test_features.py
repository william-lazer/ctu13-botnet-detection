import numpy as np
import pandas as pd

from src.features import add_basic_features, normalize_target


def test_add_basic_features_computes_log_length_and_preserves_columns():
    df = pd.DataFrame(
        {
            "Time": [0.1, 1.5, 2.0],
            "Length": [0, 64, 1500],
            "Protocol": ["TCP", "UDP", "ICMP"],
        }
    )

    out = add_basic_features(df)

    assert "log_length" in out.columns
    assert np.isclose(out.loc[0, "log_length"], 0.0)
    assert np.isclose(out.loc[1, "log_length"], np.log1p(64))
    assert out["Protocol"].tolist() == ["TCP", "UDP", "ICMP"]
    # Original input should not be mutated in place
    assert "log_length" not in df.columns


def test_normalize_target_maps_labels_to_binary():
    series = pd.Series(["Normal", "Botnet", "Background", "Botnet"])

    y = normalize_target(series)

    assert y.tolist() == [0, 1, 0, 1]
    assert pd.api.types.is_integer_dtype(y)
