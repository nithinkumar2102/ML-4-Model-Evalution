# ML-4: Model Evaluation Toolkit

A model-evaluation suite for binary classification on an **imbalanced dataset (5.5% positive class)**, covering stratified k-fold cross-validation, confusion matrices, ROC-AUC, precision-recall curves, and a written model comparison.

## Run it
```bash
pip install -r requirements.txt
python evaluate.py        # prints all metrics, writes figures/ and results.json
```
Everything is seeded (`SEED=42`), so results are reproducible. `run_output.txt` holds the output of my run.

## Setup
| Item | Choice |
|---|---|
| Data | `make_classification`, 10,000 samples, 20 features (6 informative), 1% label noise, **9,453 negative / 547 positive (5.47%)** |
| Split | 75/25 **stratified** train/test. Test set (2,500 rows, 137 positives) is never touched during CV or threshold selection |
| Models | Majority-class baseline (`DummyClassifier`), Logistic Regression (scaled, in a `Pipeline`), Random Forest (300 trees) |
| CV | `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the training set only |

**Fold logic checks:** stratification gives exactly **82 positives in every validation fold**; scaling lives inside the `Pipeline`, so it is re-fit per training fold (no leakage); the test set is held out entirely.

## 1. Stratified 5-fold cross-validation (mean ± std, training set)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC (AP) |
|---|---|---|---|---|---|---|
| Majority baseline | 0.9453 ± 0.0000 | 0.000 | 0.000 | 0.000 | 0.500 | 0.055 |
| Logistic Regression | 0.9536 ± 0.0028 | 0.854 ± 0.110 | 0.181 ± 0.037 | 0.297 ± 0.057 | 0.808 ± 0.013 | 0.416 ± 0.050 |
| Random Forest | 0.9664 ± 0.0029 | 0.958 ± 0.034 | 0.402 ± 0.046 | 0.566 ± 0.049 | 0.909 ± 0.012 | 0.715 ± 0.023 |

The fold-to-fold std is small relative to the gap between models (RF F1 is ~5 std above LR F1), so the ranking is not a lucky split. See `figures/cv_scores.png`.

## 2. Held-out test set (default threshold 0.5)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | AP | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|---|---|
| Majority baseline | 0.945 | 0.000 | 0.000 | 0.000 | 0.500 | 0.055 | 2363 | 0 | 137 | 0 |
| Logistic Regression | 0.955 | 0.903 | 0.204 | 0.333 | 0.790 | 0.403 | 2360 | 3 | 109 | 28 |
| Random Forest | 0.964 | 0.926 | 0.365 | 0.524 | 0.895 | 0.651 | 2359 | 4 | 87 | 50 |

Confusion matrices: `figures/confusion_matrices.png` · ROC: `figures/roc_curves.png` · PR: `figures/pr_curves.png`

![confusion](figures/confusion_matrices.png)
![roc](figures/roc_curves.png)
![pr](figures/pr_curves.png)

### Threshold tuning (chosen on out-of-fold training predictions, applied once to test)
| Model | Threshold | Precision | Recall | F1 | FP | FN | TP |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.280 | 0.600 | 0.328 | 0.425 | 30 | 92 | 45 |
| Random Forest | 0.223 | 0.700 | 0.562 | 0.623 | 33 | 60 | 77 |

See `figures/confusion_matrices_tuned.png`.

## 3. Why accuracy alone is misleading here
A model that **always predicts "negative"** scores **94.5% accuracy** and catches **0 of 137** positives (recall 0, F1 0). Logistic Regression's 95.5% accuracy looks only 1 point better, yet it still misses 109 of 137 positives (80%). Accuracy rewards getting the 95% majority right and barely registers the failures on the class we care about. The confusion matrix (the FN cell) and recall/F1 expose this immediately. See `figures/accuracy_trap.png`.

## 4. When is precision-recall more informative than ROC-AUC?
ROC plots TPR vs FPR. FPR = FP / (FP + TN), and with 95% negatives the TN count is huge, so even many false positives barely move FPR. ROC curves and AUC therefore look optimistic on imbalanced data. Precision = TP / (TP + FP) has no TN term, so it responds directly to false positives relative to the number of positives found, which is usually what matters operationally (how many alerts are real?).

Evidence from this experiment: Logistic Regression has a respectable **ROC-AUC of 0.79**, but its **AP is only 0.40** and its F1 is 0.33. The ROC view hides how poor it is at the positive class. The no-skill baseline is also very different: **0.5 for ROC** (a fixed diagonal) but **0.055 for PR** (the positive rate), so the PR plot shows how much headroom exists above chance. **Use PR when positives are rare and you care about the positive class; ROC is fine when classes are roughly balanced or when both error types matter equally.**

## 5. Model comparison and deployment decision
**Random Forest wins on every metric** that matters, on both CV and the test set:
- ROC-AUC 0.895 vs 0.790; AP 0.651 vs 0.403 (its PR curve dominates LR's across nearly all recall levels).
- At the default threshold it finds 50 vs 28 true positives with similarly few false positives (4 vs 3), so precision is ~0.93 for both and RF simply has far higher recall.
- After threshold tuning, RF reaches F1 0.62 (recall 0.56 at precision 0.70) versus LR's 0.43.
- CV std is small and the gap is many standard deviations wide, so this is robust.

**I would ship the Random Forest, with a tuned decision threshold (~0.22) rather than 0.5**, and I would not ship either model at the default threshold: both miss 63-80% of positives while looking "95% accurate". The right threshold is a business decision: if a missed positive (FN) is costly, as in fraud or disease screening, I would push recall higher and accept more FPs; if reviews are expensive, I would raise the threshold. The PR curve is the tool for choosing that operating point.

**Caveats / honest limits:**
- Logistic Regression is a linear model and the data has two clusters per class, so it is structurally handicapped. A tuned gradient-boosting model or class weighting might beat both, so this comparison is not exhaustive.
- Data is synthetic. Real-world gains, calibration (RF probabilities are not well calibrated), and costs of FN vs FP would need to be re-checked before deployment.
- The test set has only 137 positives, so test metrics carry noticeable uncertainty (bootstrap confidence intervals would be a good extension).
- RF is less interpretable and slower than LR; here the performance gap justifies that cost.

## Files
```
evaluate.py            # full pipeline
requirements.txt
results.json           # all numeric results
run_output.txt         # console output of my run
figures/               # confusion matrices, ROC, PR, CV boxplots, accuracy trap
```
