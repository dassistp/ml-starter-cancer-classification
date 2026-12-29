"""Model comparison for the Wisconsin breast cancer diagnostic dataset (bundled with scikit-learn)."""
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42


def load():
    """Returns X, y where y = 1 means malignant (the class we most want to catch)."""
    raw = load_breast_cancer(as_frame=True)
    X = raw.data
    y = (raw.target == 0).astype(int)   # in the original coding 0 = malignant
    return X, y


def candidates():
    return {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "k-nearest neighbours": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC()),
        "Random forest": RandomForestClassifier(n_estimators=300, random_state=SEED),
        "Gradient boosting": HistGradientBoostingClassifier(random_state=SEED),
    }


def cross_validate_all(X, y, folds=5):
    cv = StratifiedKFold(folds, shuffle=True, random_state=SEED)
    rows = {}
    for name, m in candidates().items():
        r = cross_validate(m, X, y, cv=cv, scoring=["roc_auc", "recall", "precision"])
        rows[name] = {"AUC": r["test_roc_auc"].mean(), "AUC std": r["test_roc_auc"].std(),
                      "recall": r["test_recall"].mean(), "precision": r["test_precision"].mean()}
    return pd.DataFrame(rows).T


def split(X, y):
    return train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)


def threshold_for_recall(y_true, p, target=0.98):
    """Highest threshold that still catches at least `target` of the malignant cases."""
    for t in np.sort(np.unique(p))[::-1]:
        if ((p >= t) & (np.asarray(y_true) == 1)).sum() / np.sum(y_true) >= target:
            return float(t)
    return 0.0


def scores(model, X):
    """Probability if the model has one, otherwise the decision function (fine for ranking / ROC)."""
    return model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X)
