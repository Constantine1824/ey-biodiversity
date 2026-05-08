# EY Biodiversity Challenge

This repository contains an experimental machine learning workflow for the EY Biodiversity Challenge. The project predicts frog occurrence status (`0` = absence, `1` = presence) from geographic coordinates by extracting TerraClimate variables, engineering climate descriptors, and training an ensemble of classification models.

## What This Project Does

- Loads challenge training and test coordinates from `Training_Data.csv` and `Test.csv`
- Maps each location to monthly TerraClimate raster values
- Builds climate features such as BIO-style variables, temporal statistics, seasonal contrasts, and climate regime clusters
- Trains multiple models including KNN, Random Forest, LightGBM, XGBoost, and CatBoost
- Generates out-of-fold probabilities and optimizes ensemble weights for final submissions

The current workspace is notebook-led. The main end-to-end workflow lives in `biodiversity.ipynb`, while reusable feature engineering and helper logic has been split into Python modules under `transformers/` and `helpers/`.

## Dataset Snapshot

- `Training_Data.csv`: 6,312 labeled samples with `ID`, `Latitude`, `Longitude`, and `Occurrence Status`
- `Test.csv`: 2,000 unlabeled samples with `ID`, `Latitude`, and `Longitude`
- `SampleSubmission.csv`: submission template for the binary target

## Repository Structure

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

- `transformers/bioclim_features.py`: derives BIO1-BIO19 style features and extra climate stress indicators
- `transformers/feature_engineering.py`: adds temporal stats, seasonal contrasts, and variable-specific climate summaries
- `transformers/climate_cluster_transformer.py`: adds learned climate regime clusters and provides correlation-based feature filtering
- `helpers/hyperparameter_tuning.py`: Optuna-based tuning routines for the model candidates
- `helpers/oof.py`: out-of-fold probability generation and refitting helpers
- `helpers/weighting.py`: ensemble weight optimization from OOF predictions
- `helpers/ablation_test.py`: feature category ablation experiments

## Workflow

1. Open `biodiversity.ipynb`.
2. Load the challenge CSV files.
3. Extract TerraClimate values for each coordinate from the raster products in `terraclimate/`.
4. Create engineered climate features with the modules in `transformers/`.
5. Train and compare model pipelines.
6. Generate OOF predictions, optimize ensemble weights, refit on the full training set, and export a submission CSV.

## Setup

Create an environment and install the listed dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The checked-in `requirements.txt` covers the TerraClimate access and core analysis stack. The notebook also imports additional modeling packages such as `optuna`, `lightgbm`, `xgboost`, `catboost`, and `plotly`, so those need to be installed before running the full training workflow.

## Notes

- The repository contains intermediate competition artifacts such as raster exports and old submissions.
- `Submissions/` stores generated output files from earlier experiments.
- `catboost_info/`, `__pycache__/`, and notebook checkpoint folders are generated during local runs and are excluded from version control.

## Suggested Next Step

If you want to turn this into a more reproducible project, the next practical improvement is to move the notebook pipeline into a script or package entry point that runs feature extraction, training, and submission generation end-to-end.
