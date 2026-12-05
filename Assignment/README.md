# Handling Noisy Real-World Data Using Machine Learning Models and Ensemble Learning

This assignment uses the UCI Bank Marketing dataset to compare three individual
classifiers and two ensembles. It includes exploratory analysis, leakage-safe
preprocessing, stratified cross-validation, bounded hyperparameter searches,
test-set evaluation, plots, and a short PDF report.

## Project layout

- `dataset/bank-full.csv`: validated semicolon-separated UCI dataset. The loader
  downloads it from UCI only when this file is missing.
- `notebooks/noisy_data_ml_assignment.ipynb`: explanations and the complete
  executable workflow.
- `src/`: reusable data, preprocessing, model, evaluation, visualization, and
  report-generation code.
- `results/`: generated figures, metrics, classification reports, and confusion
  matrices.
- `reports/ML_Assignment_Report.pdf`: generated from the notebook's actual run.

## Environment setup (Windows PowerShell, from the workspace root)

Reuse the workspace virtual environment; do not create another one:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r Assignment\requirements.txt
python -m ipykernel install --user --name ml_assignment --display-name "Python (ML Assignment)"
jupyter notebook Assignment\notebooks\noisy_data_ml_assignment.ipynb
```

In Jupyter, choose **Kernel → Restart Kernel and Run All Cells**. The notebook
finds `Assignment/` from either the workspace root or its own project directory.
All result paths are relative to that directory. To execute from PowerShell
without opening Jupyter:

```powershell
python -m jupyter nbconvert --to notebook --execute --inplace Assignment\notebooks\noisy_data_ml_assignment.ipynb
```

## Method and leakage controls

Exact duplicate records are removed before the stratified 80:20 split. The
held-out test partition is not used for preprocessing, feature selection,
cross-validation, or hyperparameter search. Median/mode imputation, IQR bounds,
one-hot encoding, scaling, and `SelectKBest` are fitted inside each pipeline and
therefore inside each CV training fold. The four parameter searches use a
stratified sample from the training partition to keep runtime manageable; final
models are refitted on all training rows. No nested parallelism is used.
The `duration` field is excluded from model features: it is only known after
the current call and would leak information into a prediction made before
contact. It remains available for dataset inspection and EDA.

The positive class is `yes`. Five-fold cross-validation uses a reproducible,
stratified sample of up to 8,000 rows from training data to keep RBF-SVM runtime
reasonable on an 8 GB laptop. Cross-validation reports the mean and sample
standard deviation for accuracy, precision, recall, and F1. The notebook also
reports macro/weighted F1, training-vs-fold scores, and the final one-time
test-set results. The dataset is imbalanced, so do not interpret accuracy
alone.
IQR clipping preserves the `pdays=-1` no-prior-contact sentinel and skips
zero-IQR columns so valid nonzero counts are not collapsed to a constant.

The final RBF-SVM is also fit on a reproducible stratified sample of up to
8,000 training rows because exact RBF fitting on the full training split is
quadratic and exceeded the notebook's one-hour execution limit. The other
final models are fit on the full training split; all five are evaluated on
the same untouched test rows.

## Outputs

The notebook writes `evaluation_results.csv`, `cross_validation_results.csv`,
`classification_reports.csv`, and `hyperparameter_search_results.csv` under
`results/`, along with the requested EDA, comparison, and confusion-matrix
figures. The PDF report is written under `reports/`. The report is only created
after actual evaluation results exist; it does not contain placeholder scores.
