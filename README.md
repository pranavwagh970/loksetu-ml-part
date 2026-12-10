# LokSetu ML Prototype

This folder contains a small Streamlit application for testing LokSetu complaint predictions.

The app provides:

- Priority prediction
- Department suggestion
- Possible duplicate complaint matching
- Confidence scores and simple explanations

The current data is a prototype dataset. It is not Pune-specific enough for production accuracy.

## Run with Anaconda

Open **Anaconda Prompt** and run these commands the first time:

```powershell
conda create -n loksetu-ml python=3.12 -y
conda activate loksetu-ml
cd "C:\Users\PRANAV\Documents\loksetu ml part"
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

The app normally opens at:

```text
http://localhost:8501
```

For later runs:

```powershell
conda activate loksetu-ml
cd "C:\Users\PRANAV\Documents\loksetu ml part"
python -m streamlit run streamlit_app.py
```

If `conda` is not recognized in the VS Code terminal, open Anaconda Prompt first. To enable Conda in PowerShell, run this once in Anaconda Prompt, then restart VS Code:

```powershell
conda init powershell
```

## Run with standard Python instead

Anaconda is optional. With Python 3.12 installed, run:

```powershell
cd "C:\Users\PRANAV\Documents\loksetu ml part"
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

## Saved models

On the first launch, the app trains and saves its artifacts to:

```text
models\loksetu_models.joblib
```

Later launches load this file instead of retraining. If the combined CSV changes, the app retrains automatically. To force retraining, remove the `.joblib` file and restart the app.

## Duplicate matching rules

When coordinates are provided, a possible duplicate must be:

- Within 100 metres
- Within approximately 90 days

The result is a similarity confidence score, not a guaranteed duplicate decision. A PMC officer should confirm the match.

## Main files

- `streamlit_app.py` — Streamlit interface and prediction logic
- `loksetu_combined_training_dataset.csv` — cleaned dataset used by the app
- `build_combined_dataset.ps1` — rebuilds the combined dataset
- `models/loksetu_models.joblib` — saved model artifacts
- `requirements.txt` — Python dependencies

## Model evaluation

The `evaluation` folder contains an automatic evaluation pipeline for the current Logistic Regression model. It evaluates priority and department prediction using five-fold stratified cross-validation plus a separate 20% holdout test. Results include macro F1, balanced accuracy, precision, recall, confusion matrices, and confidence-calibration metrics.

Run it from the project folder:

```powershell
python evaluation\evaluate_models.py
```

With Anaconda on Windows:

```powershell
& "C:\Users\PRANAV\anaconda3\python.exe" evaluation\evaluate_models.py
```

Results are saved in `evaluation\results\`. Duplicate detection is not evaluated until reviewed `duplicate_group_id` labels are added to the dataset.
