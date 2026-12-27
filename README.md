# CTU-13 Botnet Detection Pipeline

End-to-end packet-level botnet detection pipeline built with **Python 3.11**, **DuckDB**, **scikit-learn 1.9.1**, and **XGBoost**.

## Dataset & Storage
- Raw export: `botnet_df.csv` (72,152,222 rows, ~9.40 GiB; excluded from Git).
- Processed artifacts: ZSTD-compressed Parquet (`data/processed/botnet_df.parquet`) and a stratified dev sample (`data/processed/samples/botnet_dev_250k.parquet`, ~0.51% `Botnet`).

## Key Modeling & Leakage Findings
- **Packet-only XGBoost (`Time`, `Length`, `log_length`, `Protocol`)**: `PR-AUC = 0.3185`, `ROC-AUC = 0.9466` on the 50k holdout split (`scale_pos_weight = 194.50`).
- **Host-aggregate experiment (`Source` stats)**: Produced `PR-AUC = 1.0000` even after moving aggregation inside the training fold. A host-overlap check showed the 250k sample contains only **1 unique botnet `Source` IP**, so `GroupShuffleSplit` placed all positives in the train fold (0 positives in the 58,474-row test fold). Host-level features are therefore flagged as a capture-specific memorization risk rather than proof of unseen-host generalization.

## Usage
```powershell
python scripts\prepare_data.py
python src\train.py
python -m src.predict --threshold 0.80


# Press Ctrl+C first if the >> prompt is still active
@'
# CTU-13 Botnet Detection Pipeline

End-to-end packet-level botnet detection pipeline built with **Python 3.11**, **DuckDB**, **scikit-learn 1.9.1**, and **XGBoost**.

## Dataset & Storage
- Raw export: `botnet_df.csv` (72,152,222 rows, ~9.40 GiB; excluded from Git).
- Processed artifacts: ZSTD-compressed Parquet (`data/processed/botnet_df.parquet`) and a stratified dev sample (`data/processed/samples/botnet_dev_250k.parquet`, ~0.51% `Botnet`).

## Key Modeling & Leakage Findings
- **Packet-only XGBoost (`Time`, `Length`, `log_length`, `Protocol`)**: `PR-AUC = 0.3185`, `ROC-AUC = 0.9466` on the 50k holdout split (`scale_pos_weight = 194.50`).
- **Host-aggregate experiment (`Source` stats)**: Produced `PR-AUC = 1.0000` even after moving aggregation inside the training fold. A host-overlap check showed the 250k sample contains only **1 unique botnet `Source` IP**, so `GroupShuffleSplit` placed all positives in the train fold (0 positives in the 58,474-row test fold). Host-level features are therefore flagged as a capture-specific memorization risk rather than proof of unseen-host generalization.

## Usage
Run the commands below from the repo root with `.venv` active:
- `python scripts\prepare_data.py`
- `python src\train.py`
- `python -m src.predict --threshold 0.80`
