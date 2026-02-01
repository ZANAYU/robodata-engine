import pandas as pd
from robodata_engine.core.validate import validate_and_clean
from robodata_engine.core.config import Columns

COLS = Columns()

def test_validate_drops_bad_rows_and_sorts():
    df = pd.DataFrame([
        {COLS.timestamp: "2026-01-31T09:00:01", COLS.robot_id: "robot_01", COLS.event_type: "normal", COLS.risk_score: 0.1, COLS.features: str([0.0]*COLS.feature_dim)},
        {COLS.timestamp: None, COLS.robot_id: "robot_01", COLS.event_type: "normal", COLS.risk_score: 0.2, COLS.features: str([0.0]*COLS.feature_dim)},  # drop
        {COLS.timestamp: "bad", COLS.robot_id: "robot_02", COLS.event_type: "slip", COLS.risk_score: 0.7, COLS.features: str([0.0]*COLS.feature_dim)},  # drop
        {COLS.timestamp: "2026-01-31T09:00:03", COLS.robot_id: "robot_01", COLS.event_type: "slip", COLS.risk_score: 0.6, COLS.features: str([0.0]*COLS.feature_dim)},
        {COLS.timestamp: "2026-01-31T09:00:03", COLS.robot_id: "robot_01", COLS.event_type: "slip", COLS.risk_score: 0.6, COLS.features: str([0.0]*COLS.feature_dim)},  # dup
        {COLS.timestamp: "2026-01-31T09:00:05", COLS.robot_id: "robot_01", COLS.event_type: "slip", COLS.risk_score: 0.6, COLS.features: str([0.0]*5)},  # bad dim
    ])
    cleaned, rep = validate_and_clean(df)
    assert rep["stats"]["rows_out"] == 2
    assert cleaned.iloc[0][COLS.timestamp] <= cleaned.iloc[1][COLS.timestamp]
