# LokSetu model evaluation

This folder evaluates the current LokSetu text-classification model, Logistic Regression, using the same dataset, text fields, train/test split, and stratified cross-validation.

The evaluation script is intentionally limited to the model currently used by `streamlit_app.py`. Other model implementations may be added back later for comparison.

The pipeline evaluates both priority and department prediction. It reports accuracy, balanced accuracy, macro precision, macro recall, macro F1, weighted F1, cross-validation variation, and holdout metrics. It also writes confusion matrices and per-class reports.

## Run

From the project folder:

```powershell
python evaluation\evaluate_models.py
```

With Anaconda on Windows:

```powershell
& "C:\Users\PRANAV\anaconda3\python.exe" evaluation\evaluate_models.py
```

The generated files are written to `evaluation/results/`:

- `model_comparison.csv` — one row per model and prediction task
- `evaluation_report.json` — run settings, recommended models, and limitations
- `*_confusion_matrix.csv` — confusion matrix for each model/task
- `*_classification_report.json` — precision, recall, and F1 for each class

The report records cross-validation macro F1, with balanced accuracy as the tie-breaker. These metrics are more appropriate than choosing only by accuracy when classes are imbalanced.

Duplicate detection is reported as unavailable until the dataset contains reviewed `duplicate_group_id` labels. Once those labels exist, a separate pair/group evaluation should calculate Precision@5, Recall@5, PR-AUC, and F1 at a selected confidence threshold.
