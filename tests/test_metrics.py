import numpy as np
from robodata_engine.ml.metrics import precision_recall_f1

def test_precision_recall_f1():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])  # tp=2? actually true positives: positions 2,3 => 2; fp=1; fn=0; tn=1
    m = precision_recall_f1(y_true, y_pred)
    assert abs(m.precision - (2/3)) < 1e-9
    assert abs(m.recall - 1.0) < 1e-9
    assert m.f1 > 0.7
