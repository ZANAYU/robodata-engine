import os
import pandas as pd
import streamlit as st

from robodata_engine.core.config import Columns

COLS = Columns()

DATA_PATH = "data/processed/logs_clean.csv"
RAW_FALLBACK = "data/raw/logs.csv"
LABELS_PATH = "data/labels/labels.csv"

st.set_page_config(page_title="RoboData Engine", layout="wide")
st.title("RoboData Engine — Log Review + Labeling")

def ensure_labels_file():
    os.makedirs(os.path.dirname(LABELS_PATH), exist_ok=True)
    if not os.path.exists(LABELS_PATH):
        pd.DataFrame(columns=[COLS.timestamp, COLS.robot_id, "label"]).to_csv(LABELS_PATH, index=False)

def load_logs():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    if os.path.exists(RAW_FALLBACK):
        st.warning("Using raw logs (run `make clean` for best results).")
        return pd.read_csv(RAW_FALLBACK)
    st.error("No logs found. Run `make ingest` then `make clean`.")
    st.stop()

ensure_labels_file()
logs = load_logs()

# sidebar filters
st.sidebar.header("Filters")

robot_ids = ["(all)"] + sorted(logs[COLS.robot_id].dropna().unique().tolist())
robot = st.sidebar.selectbox("Robot", robot_ids)

event_types = ["(all)"] + sorted(logs[COLS.event_type].dropna().unique().tolist())
event = st.sidebar.selectbox("Event type", event_types)

min_score, max_score = float(logs[COLS.risk_score].min()), float(logs[COLS.risk_score].max())
score_range = st.sidebar.slider("Risk score range", min_value=0.0, max_value=1.0, value=(max(0.0, min_score), min(1.0, max_score)))

query = st.sidebar.text_input("Search (robot/event)", value="")

df = logs.copy()
if robot != "(all)":
    df = df[df[COLS.robot_id] == robot]
if event != "(all)":
    df = df[df[COLS.event_type] == event]
df = df[(df[COLS.risk_score] >= score_range[0]) & (df[COLS.risk_score] <= score_range[1])]

if query.strip():
    q = query.strip().lower()
    df = df[
        df[COLS.robot_id].astype(str).str.lower().str.contains(q)
        | df[COLS.event_type].astype(str).str.lower().str.contains(q)
    ]

df = df.sort_values(COLS.risk_score, ascending=False).reset_index(drop=True)

# show table
left, right = st.columns([2, 1], gap="large")

with left:
    st.subheader("Logs (click a row index below)")
    show_cols = [COLS.timestamp, COLS.robot_id, COLS.event_type, COLS.risk_score]
    st.dataframe(df[show_cols].head(200), use_container_width=True)

    idx = st.number_input("Row index to label (0..199 shown)", min_value=0, max_value=max(0, min(199, len(df)-1)), value=0)

with right:
    st.subheader("Selected Log Details")
    if len(df) == 0:
        st.info("No rows match filters.")
        st.stop()

    row = df.iloc[int(idx)]
    st.write(f"**timestamp:** {row[COLS.timestamp]}")
    st.write(f"**robot_id:** {row[COLS.robot_id]}")
    st.write(f"**event_type (synthetic):** {row[COLS.event_type]}")
    st.write(f"**risk_score:** {row[COLS.risk_score]:.3f}")
    st.write("**features (first 8):**")
    st.code(str(row[COLS.features])[:200] + "...")

    labels_df = pd.read_csv(LABELS_PATH)
    # check if already labeled
    already = labels_df[
        (labels_df[COLS.timestamp].astype(str) == str(row[COLS.timestamp]))
        & (labels_df[COLS.robot_id].astype(str) == str(row[COLS.robot_id]))
    ]
    if len(already) > 0:
        st.warning(f"Already labeled: {already.iloc[0]['label']}")

    label = st.radio("Label", ["normal", "anomaly", "unknown"], index=1)

    if st.button("Save Label", type="primary"):
        new_row = pd.DataFrame([{
            COLS.timestamp: str(row[COLS.timestamp]),
            COLS.robot_id: str(row[COLS.robot_id]),
            "label": label
        }])

        # remove old label if exists, then append new
        labels_df = labels_df[
            ~(
                (labels_df[COLS.timestamp].astype(str) == str(row[COLS.timestamp]))
                & (labels_df[COLS.robot_id].astype(str) == str(row[COLS.robot_id]))
            )
        ]
        labels_df = pd.concat([labels_df, new_row], ignore_index=True)
        labels_df.to_csv(LABELS_PATH, index=False)
        st.success("Saved ✅")

st.divider()
st.caption("Tip: label at least ~30 rows (normal/anomaly) then run: `make train` and `make eval`.")
