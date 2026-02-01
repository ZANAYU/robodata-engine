import os
import pandas as pd
from robodata_engine.core.dataset import parse_features_column, explode_features_to_matrix
from robodata_engine.core.config import Columns

COLS = Columns()
LABEL_MAP = {"normal": 0, "anomaly": 1, "unknown": -1}

def load_labels(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame(columns=[COLS.timestamp, COLS.robot_id, "label"])
    return pd.read_csv(path)

def build_xy(logs: pd.DataFrame, labels_df: pd.DataFrame):
    logs = parse_features_column(logs)
    merged = logs.merge(
        labels_df,
        on=[COLS.timestamp, COLS.robot_id],
        how="inner"
    )

    merged = merged[merged["label"].isin(["normal", "anomaly"])].copy()
    X = explode_features_to_matrix(merged)
    y = merged["label"].map(LABEL_MAP).astype(int).to_numpy()
    return X, y
