"""ML-4: Model Evaluation toolkit.

Compares Logistic Regression and Random Forest on an imbalanced binary
classification problem (5% positive class) using:
  * Stratified k-fold cross-validation (mean +/- std)
  * Confusion matrices on a held-out, stratified test set
  * ROC curves + AUC
  * Precision-recall curves + Average Precision
  * A majority-class baseline to show why accuracy alone is misleading

Run:  python evaluate.py
"""
import json
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve, accuracy_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# The majority baseline never predicts a positive, so precision is undefined (=0) by design.
warnings.filterwarnings("ignore", message="Precision is ill-defined")
SEED = 42
K = 5
FIG = "figures"

# ---------------------------------------------------------------- 1. Data
# 10,000 samples, ~5% positive class (e.g. fraud / disease / churn style problem).
X, y = make_classification(
    n_samples=10_000, n_features=20, n_informative=6, n_redundant=4,
    n_clusters_per_class=2, weights=[0.95, 0.05], flip_y=0.01,
    class_sep=0.8, random_state=SEED)
print(f"Class balance: {np.bincount(y)}  (positive rate = {y.mean():.2%})")

# Held-out test set (stratified so the test set keeps the 5% positive rate).
# Cross-validation is done on the TRAIN portion only -> test set stays untouched.
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=SEED)

# ---------------------------------------------------------------- 2. Models
models = {
    "Majority baseline": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=SEED),
}

# ---------------------------------------------------------------- 3. Stratified k-fold CV
# StratifiedKFold keeps the 5% positive rate inside every fold; shuffle=True with a
# fixed seed makes it reproducible. Scaling lives inside the pipeline, so it is
# re-fit on each training fold (no leakage from the validation fold).
skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=SEED)
scoring = {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
           "f1": "f1", "roc_auc": "roc_auc", "pr_auc": "average_precision"}

cv_results = {}
for name, model in models.items():
    res = cross_validate(model, X_tr, y_tr, cv=skf, scoring=scoring,
                         n_jobs=1, return_train_score=False)
    cv_results[name] = {m: (float(res[f"test_{m}"].mean()), float(res[f"test_{m}"].std()))
                        for m in scoring}
    print(f"\n{name} - {K}-fold stratified CV (mean +/- std):")
    for m, (mu, sd) in cv_results[name].items():
        print(f"  {m:9s} {mu:.4f} +/- {sd:.4f}")

# Per-fold view of positives, to show stratification works
print("\nPositives per validation fold:",
      [int(y_tr[v].sum()) for _, v in skf.split(X_tr, y_tr)])

# ---------------------------------------------------------------- 4. Held-out test evaluation
fitted, test_res, proba = {}, {}, {}
for name, model in models.items():
    model.fit(X_tr, y_tr)
    fitted[name] = model
    pred = model.predict(X_te)
    p = model.predict_proba(X_te)[:, 1]
    proba[name] = p
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    test_res[name] = dict(
        accuracy=accuracy_score(y_te, pred),
        precision=precision_score(y_te, pred, zero_division=0),
        recall=recall_score(y_te, pred),
        f1=f1_score(y_te, pred),
        roc_auc=roc_auc_score(y_te, p),
        pr_auc=average_precision_score(y_te, p),
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))

# Threshold tuning: default 0.5 is rarely right on imbalanced data. Pick the
# threshold maximising F1 using CROSS-VALIDATED out-of-fold probabilities on the
# training set (never the test set), then apply it to the test set.
from sklearn.model_selection import cross_val_predict
tuned = {}
for name in ["Logistic Regression", "Random Forest"]:
    oof = cross_val_predict(models[name], X_tr, y_tr, cv=skf, method="predict_proba")[:, 1]
    pr, rc, th = precision_recall_curve(y_tr, oof)
    f1s = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-12, None)
    t = float(th[np.argmax(f1s)])
    pred = (proba[name] >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    tuned[name] = dict(threshold=t, accuracy=accuracy_score(y_te, pred),
                       precision=precision_score(y_te, pred, zero_division=0),
                       recall=recall_score(y_te, pred), f1=f1_score(y_te, pred),
                       tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
    print(f"\n{name} @ tuned threshold {t:.3f}: " +
          ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                    for k, v in tuned[name].items() if k != 'threshold'))

print("\nTEST-SET RESULTS (threshold 0.5):")
for n, r in test_res.items():
    print(f"  {n:20s} " + " ".join(f"{k}={v:.3f}" for k, v in r.items() if isinstance(v, float)),
          f"| TN={r['tn']} FP={r['fp']} FN={r['fn']} TP={r['tp']}")

# ---------------------------------------------------------------- 5. Figures
# 5a. Confusion matrices (default threshold) incl. the majority baseline
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
for ax, (name, model) in zip(axes, fitted.items()):
    ConfusionMatrixDisplay.from_estimator(
        model, X_te, y_te, ax=ax, cmap="Blues", colorbar=False,
        display_labels=["Negative", "Positive"])
    ax.set_title(f"{name}\nacc={test_res[name]['accuracy']:.3f}  "
                 f"recall={test_res[name]['recall']:.3f}")
plt.tight_layout(); plt.savefig(f"{FIG}/confusion_matrices.png", dpi=150); plt.close()

# 5b. Confusion matrices at tuned thresholds
fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
for ax, name in zip(axes, tuned):
    pred = (proba[name] >= tuned[name]["threshold"]).astype(int)
    ConfusionMatrixDisplay.from_predictions(
        y_te, pred, ax=ax, cmap="Greens", colorbar=False,
        display_labels=["Negative", "Positive"])
    ax.set_title(f"{name} @ threshold {tuned[name]['threshold']:.2f}\n"
                 f"P={tuned[name]['precision']:.2f} R={tuned[name]['recall']:.2f} "
                 f"F1={tuned[name]['f1']:.2f}")
plt.tight_layout(); plt.savefig(f"{FIG}/confusion_matrices_tuned.png", dpi=150); plt.close()

# 5c. ROC curves (same axes)
plt.figure(figsize=(6.5, 5.5))
for name in ["Logistic Regression", "Random Forest"]:
    fpr, tpr, _ = roc_curve(y_te, proba[name])
    plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {test_res[name]['roc_auc']:.3f})")
plt.plot([0, 1], [0, 1], "k--", label="Chance (AUC = 0.500)")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate (Recall)")
plt.title("ROC curves - held-out test set"); plt.legend(loc="lower right"); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{FIG}/roc_curves.png", dpi=150); plt.close()

# 5d. Precision-recall curves (same axes) with no-skill baseline = positive rate
plt.figure(figsize=(6.5, 5.5))
for name in ["Logistic Regression", "Random Forest"]:
    pr, rc, _ = precision_recall_curve(y_te, proba[name])
    plt.plot(rc, pr, lw=2, label=f"{name} (AP = {test_res[name]['pr_auc']:.3f})")
plt.axhline(y_te.mean(), color="k", ls="--", label=f"No-skill (AP = {y_te.mean():.3f})")
plt.xlabel("Recall"); plt.ylabel("Precision")
plt.title("Precision-Recall curves - held-out test set")
plt.legend(loc="upper right"); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{FIG}/pr_curves.png", dpi=150); plt.close()

# 5e. CV score distribution per fold (mean +/- std visual)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, metric in zip(axes, ["f1", "roc_auc"]):
    data = []
    for name in ["Logistic Regression", "Random Forest"]:
        data.append(cross_validate(models[name], X_tr, y_tr, cv=skf,
                                   scoring=metric)["test_score"])
    ax.boxplot(data, tick_labels=["Logistic Regression", "Random Forest"])
    for i, d in enumerate(data, 1):
        ax.scatter([i] * len(d), d, color="k", zorder=3, s=18)
    ax.set_title(f"{K}-fold CV: {metric}"); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{FIG}/cv_scores.png", dpi=150); plt.close()

# 5f. Accuracy vs recall bar chart (the "accuracy trap")
fig, ax = plt.subplots(figsize=(7.5, 4.5))
names = list(test_res); w = 0.27; x = np.arange(len(names))
for i, m in enumerate(["accuracy", "recall", "f1"]):
    ax.bar(x + (i - 1) * w, [test_res[n][m] for n in names], w, label=m)
ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylim(0, 1.05)
ax.set_title("Accuracy looks great for everyone - recall/F1 tell the truth")
ax.legend(); ax.grid(axis="y", alpha=.3)
plt.tight_layout(); plt.savefig(f"{FIG}/accuracy_trap.png", dpi=150); plt.close()

# ---------------------------------------------------------------- 6. Save numbers
with open("results.json", "w") as f:
    json.dump(dict(cv=cv_results, test=test_res, tuned=tuned), f, indent=2)
print("\nSaved figures/ and results.json")
