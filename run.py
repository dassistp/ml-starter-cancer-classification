import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score

import pipeline as pl

X, y = pl.load()
print(f"{X.shape[0]} patients, {X.shape[1]} features, {y.mean():.1%} malignant\n")

print("5-fold cross-validation:")
cvres = pl.cross_validate_all(X, y)
print(cvres.round(3), "\n")

X_tr, X_te, y_tr, y_te = pl.split(X, y)
model = pl.candidates()["Logistic regression"].fit(X_tr, y_tr)
p = model.predict_proba(X_te)[:, 1]
print(f"Held-out test set ({len(y_te)} patients), logistic regression: AUC {roc_auc_score(y_te, p):.3f}")

print("\nConfusion matrix at threshold 0.50 (rows = actual, cols = predicted; 1 = malignant):")
print(confusion_matrix(y_te, p >= 0.5))

# Missing a cancer is worse than a false alarm, so choose the threshold on training data
# (out-of-fold would be cleaner; the training probabilities are used here to keep it simple).
t = pl.threshold_for_recall(y_tr, model.predict_proba(X_tr)[:, 1], target=0.98)
print(f"\nThreshold chosen on train for 98% recall: {t:.3f}")
print(confusion_matrix(y_te, p >= t))

imp = permutation_importance(model, X_te, y_te, scoring="roc_auc", n_repeats=20, random_state=pl.SEED)
top = pd.Series(imp.importances_mean, index=X.columns).sort_values().tail(8)
print("\nTop features by permutation importance:\n", top[::-1].round(4))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for name, m in pl.candidates().items():
    m.fit(X_tr, y_tr)
    fpr, tpr, _ = roc_curve(y_te, pl.scores(m, X_te))
    ax[0].plot(fpr, tpr, label=name)
ax[0].plot([0, 1], [0, 1], "k--", lw=0.7); ax[0].legend(fontsize=8); ax[0].set_title("ROC, held-out test set")
ax[0].set_xlabel("false positive rate"); ax[0].set_ylabel("true positive rate")
top.plot.barh(ax=ax[1]); ax[1].set_title("Permutation importance (logistic regression)")
fig.tight_layout()
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/results.png", dpi=130)
