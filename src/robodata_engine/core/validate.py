import json
import pandas as pd
from datetime import datetime
from .config import Columns
from .dataset import parse_features_column

COLS = Columns()
REQUIRED = [COLS.timestamp, COLS.robot_id, COLS.event_type, COLS.risk_score, COLS.features]

class ValidationError(Exception):
    pass

def validate_and_clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    report = {"ok": True, "errors": [], "stats": {}}

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        report["ok"] = False
        report["errors"].append(f"Missing columns: {missing}")
        raise ValidationError(report["errors"][-1])

    df = df.copy()
    df[COLS.timestamp] = pd.to_datetime(df[COLS.timestamp], errors="coerce")

    before = len(df)
    df = df.dropna(subset=[COLS.timestamp, COLS.robot_id])
    dropped = before - len(df)

    df = parse_features_column(df)
    before2 = len(df)
    df = df.dropna(subset=[COLS.features])
    dropped_features = before2 - len(df)

    # remove wrong feature dims
    df = df[df[COLS.features].apply(lambda x: len(x) == COLS.feature_dim)]

    before3 = len(df)
    df = df.drop_duplicates(subset=[COLS.timestamp, COLS.robot_id])
    deduped = before3 - len(df)

    df = df.sort_values([COLS.robot_id, COLS.timestamp]).reset_index(drop=True)

    report["stats"] = {
        "rows_in": int(before),
        "rows_out": int(len(df)),
        "dropped_missing_ts_or_robot": int(dropped),
        "dropped_bad_features": int(dropped_features),
        "deduped": int(deduped),
        "generated_at": datetime.utcnow().isoformat() + "Z",
    }
    return df, report

def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", dest="out", required=True)
    p.add_argument("--report", dest="report", required=True)
    args = p.parse_args()

    df = pd.read_csv(args.inp)
    cleaned, rep = validate_and_clean(df)
    cleaned.to_csv(args.out, index=False)

    with open(args.report, "w") as f:
        json.dump(rep, f, indent=2)

    print(f"✅ Cleaned saved to {args.out}")
    print(f"🧾 Report saved to {args.report}")

if __name__ == "__main__":
    main()
