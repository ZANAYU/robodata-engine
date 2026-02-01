import ast
import pandas as pd
from .config import Columns

COLS = Columns()

def load_logs_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

def parse_features_column(df: pd.DataFrame) -> pd.DataFrame:
    def _parse(x):
        if isinstance(x, list):
            return x
        try:
            v = ast.literal_eval(x)
            return [float(t) for t in v]
        except Exception:
            return None

    out = df.copy()
    out[COLS.features] = out[COLS.features].apply(_parse)
    return out

def explode_features_to_matrix(df: pd.DataFrame):
    import numpy as np
    feats = df[COLS.features].tolist()
    return np.array(feats, dtype=float)
