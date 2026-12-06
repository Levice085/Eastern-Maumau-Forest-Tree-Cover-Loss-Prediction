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

## 3. How to run

## 4. API usage

## 5. Project structure

## 6. Results summary

## 7. Limitations

## 8. AI Use Statement