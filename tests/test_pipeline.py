import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import pipeline as pl


def test_data_shape_and_labels():
    X, y = pl.load()
    assert X.shape == (569, 30)
    assert set(y.unique()) == {0, 1}
    assert 0.35 < y.mean() < 0.40


def test_split_is_stratified():
    X, y = pl.load()
    _, _, y_tr, y_te = pl.split(X, y)
    assert abs(y_tr.mean() - y_te.mean()) < 0.02


def test_threshold_hits_recall_target():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.6, 0.3, 0.5, 0.2, 0.1, 0.05])
    t = pl.threshold_for_recall(y, p, target=1.0)
    assert ((p >= t) & (y == 1)).sum() == 4
