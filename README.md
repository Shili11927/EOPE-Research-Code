# EOPE-Precision-Risk-Stratification

This repository contains the source code and analytical workflow for the study: **"Integration of Angiogenic Pathway-Related Proteomics and Clinical Features via Ensemble Learning for Precision Risk Stratification of Early-Onset Preeclampsia"**.

## Overview
This study utilizes a Stacking-based ensemble learning approach (integrating Random Forest, XGBoost, and LightGBM) to develop a precision risk stratification framework for Early-Onset Preeclampsia (EOPE).

## Repository Structure
- `/data`: (Placeholder) Data should be requested from the corresponding author.
- `/scripts`:
    - `01_preprocessing.py`: Data cleaning and normalization procedures.
    - `02_feature_selection.py`: LASSO regression and Boruta algorithm implementation.
    - `03_model_training.py`: Training the Stacking ensemble model with 5-fold cross-validation.
    - `04_shap_analysis.py`: Model interpretability using SHAP values.
- `requirements.txt`: List of required Python packages and versions.

## Requirements
To run the scripts, ensure you have the following installed:
```bash
pip install -r requirements.txt