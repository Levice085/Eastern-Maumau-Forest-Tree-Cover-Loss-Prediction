# Eastern Mau Forest Tree-Cover Loss Detection — 2025

[Open the interactive map](https://eastern-maumau-forest-tree-cover-loss-prediction-ig7kknofa5n6d.streamlit.app/)

## 1. Problem and dataset
We are detecting the areas in Eastern Mau Forest that experienced tree loss in 2025. Conservation teams could use this results to perfrom inspections on areas that have experienced tree loss and confirm to ensure they save on time and resources to traverse an entire forest

**Dataset**
5,000 ground cells, with 6 predictors derived from Sentiel-2 measurements for 2024 and 2025.

| Source | Purpose |
|---|---|
| Sentinel-2 | Reflectance measurements used to calculate the predictors. |
| Hansen | The reference loss/no-loss label and the grid for our ground cells. |
| Cloud Score+ | Helps remove clouds and shadows; it is not a predictor. |
| Dynamic World | Provisional late-2024 tree-cover mask; it is not a predictor. |

**Target**
`loss_2025`, where 0 means no reference loss detected and 1 means reference loss detected in 2025

## 2. Installation

## 3. How to run

## 4. API usage

## 5. Project structure

## 6. Results summary

## 7. Limitations

## 8. AI Use Statement