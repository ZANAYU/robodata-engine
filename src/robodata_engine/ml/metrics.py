from dataclasses import dataclass
import numpy as np

@dataclass
class Metrics:
    accuracy: float
    precision: float
    recall: float
    f1: float

def precision_recall_f1(y_true: np.ndarray, y_pred: np.ndarray) -> Metrics:
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    acc = (tp + tn) / max(1, (tp + tn + fp + fn))
    prec = tp / max(1, (tp + fp))
    rec = tp / max(1, (tp + fn))
    f1 = 0.0 if (prec + rec) == 0 else (2 * prec * rec) / (prec + rec)
    return Metrics(acc, prec, rec, f1)
