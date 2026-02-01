import os
import pandas as pd
from fastapi import APIRouter, HTTPException

from robodata_engine.core.config import Columns
from .schemas import LabelsIn, HealthOut

COLS = Columns()

LOGS_PATH = "data/processed/logs_clean.csv"
RAW_FALLBACK = "data/raw/logs.csv"
LABELS_PATH = "data/labels/labels.csv"
LEADERBOARD_PATH = "reports/leaderboard.csv"

router = APIRouter()

def _load_logs():
    if os.path.exists(LOGS_PATH):
        return pd.read_csv(LOGS_PATH)
    if os.path.exists(RAW_FALLBACK):
        return pd.read_csv(RAW_FALLBACK)
    raise HTTPException(status_code=404, detail="Logs not found. Run make ingest + make clean.")

def _ensure_labels():
    os.makedirs(os.path.dirname(LABELS_PATH), exist_ok=True)
    if not os.path.exists(LABELS_PATH):
        pd.DataFrame(columns=[COLS.timestamp, COLS.robot_id, "label"]).to_csv(LABELS_PATH, index=False)

@router.get("/health", response_model=HealthOut)
def health():
    return {"status": "ok"}

@router.get("/logs")
def get_logs(limit: int = 100, robot_id: str | None = None):
    df = _load_logs()
    if robot_id:
        df = df[df[COLS.robot_id] == robot_id]
    df = df.head(max(1, min(2000, limit)))
    return df.to_dict(orient="records")

@router.post("/labels")
def post_labels(payload: LabelsIn):
    _ensure_labels()
    labels_df = pd.read_csv(LABELS_PATH)

    incoming = pd.DataFrame([x.model_dump() for x in payload.items])
    if not set([COLS.timestamp, COLS.robot_id, "label"]).issubset(incoming.columns):
        raise HTTPException(status_code=400, detail="Bad payload")

    # upsert by (timestamp, robot_id)
    merged = labels_df.copy()
    for _, r in incoming.iterrows():
        merged = merged[
            ~(
                (merged[COLS.timestamp].astype(str) == str(r[COLS.timestamp]))
                & (merged[COLS.robot_id].astype(str) == str(r[COLS.robot_id]))
            )
        ]
        merged = pd.concat([merged, pd.DataFrame([r])], ignore_index=True)

    merged.to_csv(LABELS_PATH, index=False)
    return {"saved": len(incoming)}

@router.get("/leaderboard")
def leaderboard():
    if not os.path.exists(LEADERBOARD_PATH):
        raise HTTPException(status_code=404, detail="Leaderboard not found. Run make eval.")
    df = pd.read_csv(LEADERBOARD_PATH)
    return df.to_dict(orient="records")
