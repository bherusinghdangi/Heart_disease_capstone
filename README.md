# Heart Disease Prediction: End-to-End Classical ML Pipeline

Predicts whether a patient has heart disease from 13 clinical measurements, compares five classifiers, explains the errors with a confusion matrix and precision/recall analysis, and checks whether patients form natural groups with K-Means and hierarchical clustering.

Built with Python, pandas, scikit-learn, SciPy, matplotlib and seaborn.

## Problem

Given a patient's age, sex, chest pain type, blood pressure, cholesterol, ECG results and a few other measurements, classify whether heart disease is present. The original dataset labels severity from 0 to 4. I converted it to a binary label (0 = no disease, 1 = disease present).

- **Data:** `heart_disease.csv`, 303 patients, 13 features, 45.9% with disease
- **Split:** 242 training rows, 61 held-out test rows (stratified)

## Approach

1. **Cleaning and EDA.** Checked duplicates (none), found 6 missing values in `ca` and `thal`, and plotted class balance, feature distributions by outcome and correlations.
2. **Leak-free preprocessing.** Median imputation and scaling for numeric columns, most-frequent imputation and one-hot encoding for categorical columns, all inside a scikit-learn `Pipeline` so nothing from the test data is used during fitting.
3. **Model comparison.** Logistic Regression, Naive Bayes, SVM (RBF kernel), Decision Tree and Random Forest, compared with 5-fold stratified cross-validation on the training data only.
4. **Tuning.** Small grid search per model, scored by ROC-AUC.
5. **Final test.** The model with the best cross-validated score was evaluated once on the held-out test set.
6. **Error analysis.** Confusion matrix, precision, recall and specificity worked out from the raw counts, a precision-recall curve, and a threshold table showing how moving the decision threshold trades missed patients against false alarms.
7. **Uncertainty.** Bootstrapped the test predictions (2,000 resamples) to get a 95% interval for accuracy.
8. **Interpretation.** Logistic Regression coefficients, Random Forest importances and a plotted Decision Tree.
9. **Unsupervised view.** K-Means (k chosen with the elbow plot and silhouette score) and Ward hierarchical clustering with a dendrogram, compared with the true labels afterwards.

## Results

**Cross-validation on training data (5 folds, default settings)**

| Model | Accuracy | Recall | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 84.7% | 78.3% | 0.904 |
| Decision Tree | 77.3% | 72.9% | 0.832 |
| Random Forest | 82.6% | 79.2% | 0.897 |
| Naive Bayes | 71.9% | 84.6% | 0.877 |
| SVM (RBF) | 82.6% | 78.3% | 0.884 |

**Held-out test set (tuned models, n = 61)**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 88.5% | 83.9% | 92.9% | 0.881 | 0.968 |
| Decision Tree | 86.9% | 85.7% | 85.7% | 0.857 | 0.871 |
| Random Forest | 86.9% | 83.3% | 89.3% | 0.862 | 0.952 |
| Naive Bayes | 88.5% | 83.9% | 92.9% | 0.881 | 0.976 |
| SVM (RBF) | 86.9% | 81.2% | 92.9% | 0.867 | 0.953 |

**Selected model: Logistic Regression** (chosen by cross-validated ROC-AUC, 0.904).

- Test accuracy **88.5%**, precision **83.9%**, recall **92.9%**, ROC-AUC **0.968**
- Confusion matrix: 26 true positives, 28 true negatives, 5 false alarms, 2 missed patients
- 95% bootstrap interval for test accuracy: **80.3% to 96.7%**

**Clustering (labels not used to form the groups)**

| Method | Silhouette | Adjusted Rand index vs disease label |
|---|---|---|
| K-Means (k = 2) | 0.169 | 0.253 |
| Hierarchical, Ward (k = 2) | 0.159 | 0.232 |

The two methods agree with each other only moderately (adjusted Rand index 0.308).

### Honest reading of the results

- Logistic Regression, Random Forest, Naive Bayes and SVM are tied within noise on tuned cross-validation (about 0.90 ROC-AUC each). Logistic Regression was selected because it scored marginally highest and is easiest to explain. The Decision Tree is clearly weaker.
- Rankings on the test set differ slightly from cross-validation. With 61 test patients that is noise, and the model was chosen on training cross-validation only.
- The bootstrap interval above is wider than the gap between the top models.
- Naive Bayes assumes the features are independent, which is not true for clinical measurements, so it is treated as a baseline.
- The silhouette scores are low, so patients do not form clearly separated groups. The clusters still differ in disease rate, but they recover only part of the signal the supervised models use, and the two clustering methods disagree noticeably.
- Features that raised predicted risk most in the Logistic Regression: sex, cp_4.0, thal_7.0, ca_2.0, slope_2.0. Features that lowered it most: ca_0.0, cp_1.0, cp_3.0, thal_3.0, slope_1.0.

## Limitations

- Small dataset from a single hospital cohort, so results may not transfer to other populations.
- Collapsing severity levels 1-4 into one class discards information.
- The threshold table is computed on the test set for illustration only. A real project would pick the threshold with cross-validation on the training data.
- Clustering uses distances over mixed numeric and one-hot features, which is a rough fit.
- This is a learning project, not a medical device.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook heart_disease_capstone.ipynb
```

Run all cells. The notebook reads `heart_disease.csv` from the same folder and writes `results.json`.

## Files

| File | Purpose |
|---|---|
| `heart_disease_capstone.ipynb` | Full analysis with outputs |
| `heart_disease.csv` | Dataset |
| `requirements.txt` | Python dependencies |

## Possible next steps

Repeated cross-validation, gradient boosting, SHAP explanations, threshold selection by cross-validation, a multi-class or ordinal model using the original 0-4 labels, and a small Streamlit demo.
