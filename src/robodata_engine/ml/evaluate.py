import argparse
import json
import os
import time
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from robodata_engine.ml.metrics import precision_recall_f1
from robodata_engine.ml.features import build_xy, load_labels

def _save_confusion(cm, out_path: str):
    fig = plt.figure()
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.xlabel("Pred")
    plt.ylabel("True")
    plt.xticks([0, 1], ["normal", "anomaly"])
    plt.yticks([0, 1], ["normal", "anomaly"])
    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, str(v), ha="center", va="center")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--sk", required=True)
    p.add_argument("--torch", required=False, dest="torch_path")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)

    logs = pd.read_csv(args.data)
    labels = load_labels(args.labels)
    X, y = build_xy(logs, labels)
    if len(y) < 30:
        raise SystemExit("Not enough labeled rows. Label at least ~30 rows in the UI (normal/anomaly).")

    results = []

    # sklearn
    sk_model = joblib.load(args.sk)
    t0 = time.time()
    sk_pred = sk_model.predict(X)
    sk_time = time.time() - t0
    sk_m = precision_recall_f1(y, sk_pred)
    cm_sk = confusion_matrix(y, sk_pred, labels=[0, 1])
    _save_confusion(cm_sk, os.path.join(args.out, "cm_sklearn.png"))
    results.append({
        "model": "LogisticRegression",
        "accuracy": sk_m.accuracy,
        "precision": sk_m.precision,
        "recall": sk_m.recall,
        "f1": sk_m.f1,
        "eval_time_sec": sk_time
    })

    # leaderboard
    df = pd.DataFrame(results).sort_values("f1", ascending=False)
    df.to_csv(os.path.join(args.out, "leaderboard.csv"), index=False)

    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("✅ Evaluation complete")
    print(df)

if __name__ == "__main__":
    main()
