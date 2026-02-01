import argparse
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from robodata_engine.ml.features import build_xy, load_labels

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    logs = pd.read_csv(args.data)
    labels = load_labels(args.labels)

    X, y = build_xy(logs, labels)
    if len(y) < 30:
        raise SystemExit("Not enough labeled rows. Label at least ~30 rows in the UI (normal/anomaly).")

    clf = LogisticRegression(max_iter=200)
    clf.fit(X, y)

    joblib.dump(clf, args.out)
    print(f"✅ Saved sklearn model to {args.out}")

if __name__ == "__main__":
    main()
