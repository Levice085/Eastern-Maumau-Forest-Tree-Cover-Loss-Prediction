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

## 5. Project structure

## 6. Results summary

## 7. Limitations

## 8. AI Use Statement