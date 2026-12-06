# Eastern Mau Forest Tree-Cover Loss Detection — 2025

[Open the interactive map](https://eastern-maumau-forest-tree-cover-loss-prediction-ig7kknofa5n6d.streamlit.app/)

## 1. Problem and dataset
**Problem**

Can Sentinel-2 measurements detect tree-cover loss during 2025 at locations that were likely covered by trees in the late 2024 in Eastern Mau Forest to help conversation treams prioritize areas for field verification?

**Dataset**
5,000 ground cells, with 6 predictors derived from Sentiel-2 measurements for late December 2024 and late December 2025.

| Source | Purpose |
|---|---|
| Sentinel-2 | Reflectance measurements used to calculate the predictors. |
| Hansen | The reference loss/no-loss label and the grid for our ground cells. |
| Cloud Score+ | Helps remove clouds and shadows; it is not a predictor. |
| Dynamic World | Provisional late-2024 tree-cover mask; it is not a predictor. |

**Predictors**

- `NDVI_2024`: vegetation index for the 2024 baseline.
- `NDVI_2025`: vegetation index for the 2025 follow-up.
- `NDMI_2024`: mositure index for the 2024 baseline.
- `NDMI_2025`: moisture index for 2025 follow-up.
- `NIR_change`: near-infrared reflectance in 2025 - 2024.
- `SWIR_change`: shortwave-infrared band 2 reflectance in 2025 - 2024

**Target**

`loss_2025`, where 0 means no reference loss detected and 1 means reference loss detected in 2025.

**Scope**

Binary classification at sampled locations; the map does not classify every location across the forest.

## 2. Installation

The project uses Python 3.14 and uv for dependency management.
The development environment used Python 3.14.7.

### Prerequisites

- Git
- uv: https://docs.astral.sh/uv/getting-started/installation/

### Download the project

```bash
git clone https://github.com/Levice085/Eastern-Maumau-Forest-Tree-Cover-Loss-Prediction.git
cd Eastern-Maumau-Forest-Tree-Cover-Loss-Prediction
```

### Set up the environment

Run these commands from the project root, which contains
`pyproject.toml` and `uv.lock`:

```bash
uv python install 3.14
uv sync --locked --python 3.14
```

This creates a `.venv` environment and installs the dependencies
recorded in `uv.lock`.

### Check the installation

```bash
uv run --locked python --version
uv run --locked python -c "import pandas, sklearn, fastapi, streamlit; print('Dependencies imported successfully')"
```

Use `uv run` to execute project commands inside this environment.

## 3. How to run

Run all commands from the project root after completing installation.

### 3.1 Reproduce training and evaluation

Ensure the dataset is available at `datasets/mau_2025.csv`.

First, register the project's Python environment as a notebook kernel
once per environment:

```bash
uv run --locked python -m ipykernel install --sys-prefix --name mau-forest --display-name "Mau Forest (uv)"
```

Execute the complete notebook:

```bash
uv run --locked python -m nbconvert --to notebook --execute tree_loss_detection.ipynb --output tree_loss_detection_executed.ipynb --ExecutePreprocessor.kernel_name=mau-forest --ExecutePreprocessor.timeout=1800
```

The notebook performs data validation, EDA, spatial cross-validation,
hyperparameter tuning, final evaluation, and example predictions.

Outputs include:

- `tree_loss_detection_executed.ipynb`: notebook with execution outputs.
- `models/mau_tree_loss_pipeline.joblib`: fitted preprocessing and model.
- `results/model_comparison.csv`: cross-validation comparison.
- `results/test_metrics.csv`: final test metrics.
- `results/test_confusion_matrix.csv`: final confusion matrix.
- Candidate-model tuning results in `results/`.

Rerunning the notebook replaces the saved model and generated result
files. It also regenerates `requirements.txt` and `python_version.txt`.

### 3.2 Generate predictions using the saved model

```bash
uv run --locked python run.py tests/valid_records.json --output results/predictions.json
```

The input file must contain a JSON list of observations, each containing
the six required predictors.

Predictions are printed in the terminal and saved to
`results/predictions.json`.

### 3.3 Start the FastAPI application

```bash
uv run --locked python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open:

- Home: http://127.0.0.1:8000/
- Health check: http://127.0.0.1:8000/health
- Interactive API documentation: http://127.0.0.1:8000/docs

The application loads the saved model when it starts.

### 3.4 Start the Streamlit dashboard

```bash
uv run --locked python -m streamlit run dashboard/streamlit_app.py --server.port 8501
```

Open http://localhost:8501 to explore the sampled locations.

The dashboard loads the saved model directly and can run independently
of the FastAPI application.

Press Ctrl+C in the relevant terminal to stop either application.
Use separate terminals to run both simultaneously.

### 3.5 Run the tests

```bash
uv run --locked python -m pytest tests -q
```

The terminal displays the test results and details of any failures.

## 4. API usage

Start the API using the command in section 3.3, then open
http://127.0.0.1:8000/docs.

Expand `POST /predict`, click **Try it out**, paste a request below,
and click **Execute**.

### Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Returns the application description and label meanings. |
| GET | `/health` | Returns `{"status": "ok"}` when the application is running. |
| POST | `/predict` | Accepts observations and returns model predictions. |

### Request and response format

A prediction request contains a `records` list. Each observation must
contain the six numeric predictors.

The response contains:

- `predictions`: predicted labels in the same order as the input records.
- `count`: number of observations processed.

Label `0` means predicted no tree-cover loss, and label `1` means
predicted tree-cover loss in 2025.

### Valid example 1

Request:

```json
{
  "records": [
    {
      "NDVI_2024": 0.3283264,
      "NDVI_2025": 0.49705863,
      "NDMI_2024": 0.26934364,
      "NDMI_2025": 0.20989493,
      "NIR_change": -0.057863146,
      "SWIR2_change": -0.017960086
    }
  ]
}
```

Recorded response — HTTP 200:

```json
{"predictions": [0], "count": 1}
```

### Valid example 2

Request:

```json
{
  "records": [
    {
      "NDVI_2024": 0.55585736,
      "NDVI_2025": 0.40035802,
      "NDMI_2024": 0.27646115,
      "NDMI_2025": -0.11172022,
      "NIR_change": -0.113526225,
      "SWIR2_change": 0.054519266
    }
  ]
}
```

Recorded response — HTTP 200:

```json
{"predictions": [1], "count": 1}
```

### Valid example 3

Request:

```json
{
  "records": [
    {
      "NDVI_2024": 0.520861,
      "NDVI_2025": 0.7344431,
      "NDMI_2024": 0.30032554,
      "NDMI_2025": 0.17443089,
      "NIR_change": -0.054868206,
      "SWIR2_change": -0.0015711933
    }
  ]
}
```

Recorded response — HTTP 200:

```json
{"predictions": [0], "count": 1}
```

### Invalid example: missing predictor

This request omits `NDVI_2024`:

```json
{
  "records": [
    {
      "NDVI_2025": 0.49705863,
      "NDMI_2024": 0.26934364,
      "NDMI_2025": 0.20989493,
      "NIR_change": -0.057863146,
      "SWIR2_change": -0.017960086
    }
  ]
}
```

Recorded response — HTTP 422:

```json
{
  "detail": "Observation 1: missing features ['NDVI_2024']; unexpected features []."
}
```

## 5. Project structure

| File or folder | Responsibility |
|---|---|
| `datasets/` | Contains the extracted dataset, `mau_2025.csv`. |
| `mau_forest_2025_geemap_extraction.ipynb` | Extracts satellite measurements and reference labels using Earth Engine. |
| `tree_loss_detection.ipynb` | Performs validation, EDA, model comparison, tuning, and evaluation. |
| `src/preprocessing.py` | Defines `Preprocessor`, which builds feature-selection and optional scaling steps. |
| `src/predictor.py` | Defines `Predictor`, which loads the saved pipeline, validates inputs, and generates predictions. |
| `models/` | Stores the fitted pipeline. |
| `results/` | Stores evaluation metrics, tuning results, predictions, and test output. |
| `app/main.py` | Provides the FastAPI endpoints. |
| `dashboard/streamlit_app.py` | Displays the interactive sampled-location map. |
| `tests/` | Contains automated tests and example input records. |
| `run.py` | Generates predictions from a JSON input file. |
| `pyproject.toml` and `uv.lock` | Define dependencies and their locked versions. |

The training notebook also defines two classes:
- `ModelTrainer`: runs hyperparameter searches and stores the fitted search.
- `ModelEvaluator`: calculates evaluation metrics and the confusion matrix.

## 6. Results summary

Models were compared using three-fold geographic cross-validation,
with mean F1 as the selection metric.

| Model | Mean validation F1 | Selected settings |
|---|---:|---|
| Decision stump | 0.723 | max_depth=1; fixed baseline |
| RBF SVM | 0.715 | C=1, gamma=0.01, class_weight=None |
| Random forest | 0.714 | max_depth=10, min_samples_leaf=5, class_weight="balanced" |
| Logistic regression | 0.699 | C=10, class_weight=None |

The decision stump was selected. The small differences between models
should be interpreted alongside the substantial variation across folds.

### Final test performance

The geographically held-out test set contained 2,042 observations,
including 33 reference loss cells.

| Metric | Score |
|---|---:|
| Accuracy | 0.990 |
| Precision | 0.724 |
| Recall | 0.636 |
| F1 | 0.677 |
| ROC-AUC | 0.816 |
| Average precision | 0.467 |

The model detected 21 of 33 reference loss cells, missed 12, and
produced 8 false alerts. High accuracy partly reflects the large
proportion of no-loss observations.

## 7. Limitations

- **Sampled coverage:** The map displays 5,000 sampled locations.
  It does not provide complete forest coverage or estimates of total
  tree-loss area.

- **Detection errors:** The model missed 12 of the 33 reference loss
  cells in the test set and produced 8 false alerts.

- **Limited evaluation:** Only 33 test observations represented loss,
  and performance varied across geographic validation folds.

- **Reference uncertainty:** Hansen loss labels and the Dynamic World
  tree-cover mask can contain errors and were not independently
  verified through field observations.

- **Temporal coverage:** The predictors use late-December observations.
  Clouds and acquisition dates can leave some changes unobserved.
  Performance in other years or forests has not been established.

- **Responsible use:** Predictions should guide field verification.
  They do not establish the cause or legality of tree-cover loss.

## 8. AI Use Statement

I used ChatGPT (OpenAI) for conceptual explanations, debugging, revising code, deployment guidance, and drafting
and editing this README.

Assistance covered Earth Engine data extraction, geographic splitting,
preprocessing, class design, model training and evaluation, automated
tests, the FastAPI interface, and the Streamlit dashboard.

Typical requests included explaining geographic validation, diagnosing
Python errors, structuring classes, and displaying sampled predictions
on an interactive map.

I adapted the suggestions, ran the project in my environment, corrected
implementation errors, and checked prediction outputs, invalid-input
handling, automated test results, and the deployed dashboard. The
reported performance figures come from my recorded project runs.

I am responsible for the submitted code, documentation, and interpretation
of the results.