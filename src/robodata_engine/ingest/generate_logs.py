import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from robodata_engine.core.config import Columns

COLS = Columns()

def generate_logs(n: int = 2000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = datetime(2026, 1, 31, 9, 0, 0)

    robot_ids = [f"robot_{i:02d}" for i in range(1, 9)]

    rows = []
    t = start
    for _ in range(n):
        t = t + timedelta(seconds=int(rng.integers(1, 8)))
        rid = robot_ids[int(rng.integers(0, len(robot_ids)))]

        # mostly normal events
        r = rng.random()
        if r < 0.80:
            event = "normal"
        elif r < 0.92:
            event = "slip"
        else:
            event = "collision_risk"

        x = rng.normal(0, 1, size=(COLS.feature_dim,))
        if event == "slip":
            x[0:3] += 1.5
        elif event == "collision_risk":
            x[3:6] += 2.0

        base = 0.1 if event == "normal" else (0.6 if event == "slip" else 0.85)
        risk = float(np.clip(base + rng.normal(0, 0.08), 0, 1))

        rows.append({
            COLS.timestamp: t.isoformat(),
            COLS.robot_id: rid,
            COLS.event_type: event,
            COLS.risk_score: risk,
            COLS.features: str(list(map(float, x.tolist()))),  # store as string for CSV
        })

    return pd.DataFrame(rows)
