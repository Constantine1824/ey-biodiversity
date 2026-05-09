# EY Biodiversity Challenge

Notebook-first machine learning workflow for predicting frog presence or absence from location data using TerraClimate climate variables.

## Overview

This repository explores a biodiversity classification task from the EY Biodiversity Challenge. Given a set of latitude and longitude coordinates, the goal is to predict `Occurrence Status`:

- `1` = frog species present
- `0` = frog species absent

The project combines geospatial climate extraction, climate-specific feature engineering, model tuning, and weighted ensembling. The main experimentation flow lives in `biodiversity.ipynb`, with reusable logic split into `transformers/` and `helpers/`.

## What Is In This Repo

- TerraClimate raster extraction for each sample location
- BIO-style climate feature generation
- Temporal and seasonal feature engineering
- Climate regime clustering as learned features
- Hyperparameter tuning for multiple model families
- Out-of-fold prediction generation and ensemble weight optimization
- Submission file generation for the competition

## Data

| File | Description |
| --- | --- |
| `Training_Data.csv` | 6,312 labeled samples with `ID`, `Latitude`, `Longitude`, and `Occurrence Status` |
| `Test.csv` | 2,000 unlabeled samples used for final inference |
| `SampleSubmission.csv` | Submission template for the challenge |

## Approach

The end-to-end workflow is:

1. Load coordinate-based training and test data.
2. Map each point to monthly TerraClimate raster values.
3. Build engineered climate features, including:
   - BIO1-BIO19 style variables
   - temporal summary statistics
   - seasonal contrasts
   - variable-specific climate summaries
   - climate cluster features
4. Train and compare model pipelines such as KNN, Random Forest, LightGBM, XGBoost, and CatBoost.
5. Generate out-of-fold probabilities and optimize ensemble weights.
6. Refit selected models on the full training set and export predictions for submission.

## Repository Layout

```text
.
|-- biodiversity.ipynb
|-- Biodiversity_Challenge_Benchmark.ipynb
|-- Training_Data.csv
|-- Test.csv
|-- SampleSubmission.csv
|-- helpers/
|   |-- ablation_test.py
|   |-- hyperparameter_tuning.py
|   |-- oof.py
|   `-- weighting.py
|-- transformers/
|   |-- bioclim_features.py
|   |-- climate_cluster_transformer.py
|   `-- feature_engineering.py
|-- terraclimate/
|   |-- TerraClimate.ipynb
|   `-- *.tiff
`-- Submissions/
```

## Key Modules

| Path | Purpose |
| --- | --- |
| `transformers/bioclim_features.py` | Builds BIO1-BIO19 style features and domain-specific climate stress indicators |
| `transformers/feature_engineering.py` | Adds temporal statistics, seasonal contrasts, and additional climate-derived features |
| `transformers/climate_cluster_transformer.py` | Adds learned climate regime cluster features and correlation-based feature filtering |
| `helpers/hyperparameter_tuning.py` | Runs Optuna-based tuning across the model candidates |
| `helpers/oof.py` | Generates out-of-fold probabilities and refits models on all training data |
| `helpers/weighting.py` | Optimizes ensemble weights from OOF predictions |
| `helpers/ablation_test.py` | Compares feature groups through ablation experiments |

## Getting Started

Create a virtual environment and install the baseline dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Then open the notebooks:

- `terraclimate/TerraClimate.ipynb` for TerraClimate data access and raster preparation
- `biodiversity.ipynb` for feature engineering, training, ensembling, and submission generation

## Dependency Note

The current `requirements.txt` covers the TerraClimate access and core analysis stack. The full modeling workflow in `biodiversity.ipynb` also imports packages such as:

- `plotly`
- `optuna`
- `lightgbm`
- `xgboost`
- `catboost`

Install those separately before running the full notebook pipeline.

## Project Status

This is currently a research-style, notebook-centric repository. It is useful for experimentation and competition iteration, but it is not yet packaged as a fully reproducible command-line pipeline.

## Next Improvement

The most practical next step would be to move the notebook workflow into a scriptable pipeline so feature extraction, training, and submission generation can be reproduced end-to-end with one command.
