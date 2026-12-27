import runpy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

MAX_SCRIPT_SECONDS = 5.0


def _synthetic_ctu13_df(labels: list[str]) -> pd.DataFrame:
    n = len(labels)
    hosts = [f"10.0.0.{i % 6 + 1}" for i in range(n)]
    protocols = ["TCP", "UDP", "ICMP"]
    return pd.DataFrame(
        {
            "Time": np.linspace(0.1, 10.0, n),
            "Length": np.linspace(60, 1400, n),
            "Protocol": [protocols[i % len(protocols)] for i in range(n)],
            "Source": hosts,
            "Traffic": labels,
        }
    )


@pytest.mark.integration
def test_check_host_leakage_script_with_mocked_parquet(monkeypatch, capsys, tmp_path):
    labels = ["Normal"] * 24 + ["Botnet"] * 6
    df = _synthetic_ctu13_df(labels)
    fake_parquet = tmp_path / "mock_sample.parquet"

    def fake_read_parquet(path, *args, **kwargs):
        assert Path(path) == fake_parquet
        return df.copy()

    monkeypatch.setattr(pd, "read_parquet", fake_read_parquet)
    monkeypatch.setattr("src.config.DATA_SAMPLE_PARQUET", fake_parquet)

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "check_host_leakage.py"
    start = time.perf_counter()
    runpy.run_path(str(script_path), run_name="__main__")
    elapsed = time.perf_counter() - start

    out = capsys.readouterr().out
    assert "Host-disjoint train/test rows:" in out
    assert "Host-disjoint positive test labels:" in out
    assert "Host-disjoint PR-AUC:" in out
    assert elapsed < MAX_SCRIPT_SECONDS, f"check_host_leakage.py took {elapsed:.2f}s"


@pytest.mark.integration
def test_check_host_leakage_script_zero_positive_labels(monkeypatch, capsys, tmp_path):
    df = _synthetic_ctu13_df(["Normal"] * 30)
    fake_parquet = tmp_path / "mock_zero_pos.parquet"

    monkeypatch.setattr(pd, "read_parquet", lambda *a, **kw: df.copy())
    monkeypatch.setattr("src.config.DATA_SAMPLE_PARQUET", fake_parquet)

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "check_host_leakage.py"
    start = time.perf_counter()
    runpy.run_path(str(script_path), run_name="__main__")
    elapsed = time.perf_counter() - start

    out = capsys.readouterr().out
    assert "Host-disjoint positive test labels: 0" in out
    assert "N/A (zero positives)" in out
    assert elapsed < MAX_SCRIPT_SECONDS, f"check_host_leakage.py took {elapsed:.2f}s"
