# Stroke-Status Classification Demo (Streamlit)

Research demonstration for the WQD7025 project
*The Effect of Class Weighting on the Performance of Machine Learning Models for Stroke Prediction* (HE SHAN, 23054289).

The app loads the twelve saved pipelines from the study and shows, for the same person, the prediction of the
unweighted model and the class-weighted model side by side. It is a research demonstration only. It is not a
diagnostic tool.

## Folder contents

| File | Purpose |
|---|---|
| `app.py` | The Streamlit app |
| `models/` | 12 saved pipelines: `{NHANES or NHIS}_{LR, DT or RF}_{Unweighted or Weighted}.joblib` |
| `results/test_results.csv` | Test-set results shown in the third tab |
| `example_batch.csv` | Example input file for the batch tab |
| `requirements.txt` | Package versions |
| `.streamlit/config.toml` | Display settings |

## How to run

1. Install Python 3.13 and the packages: `pip install -r requirements.txt`
   (scikit-learn must be version 1.9.1, the version used to save the models).
2. Open a terminal in this folder and run: `streamlit run app.py`
3. The browser opens at `http://localhost:8501`.

## How to use

1. In the sidebar, choose the training dataset (NHANES 2011–2023 or 2024 NHIS) and the algorithm.
2. **Single person** tab: enter the eleven predictors. The app shows both models' predicted probabilities and
   classes at the fixed 0.50 threshold.
3. **Batch file** tab: upload a CSV file with the eleven predictor columns. The app adds both models'
   predictions and lets you download the result.
4. **Test-set performance** tab: the held-out test results from the study, including false positives per
   true positive.
