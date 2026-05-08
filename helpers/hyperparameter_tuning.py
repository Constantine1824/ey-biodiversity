"""
hyperparameter_tuning.py
=======================
Hyperparameter tuning using Optuna for:
- MLPClassifier
- SVC
- KNN
- LightGBM
- CatBoost
- RandomForest

Optimizes for F1 score using cross-validation.
"""

import warnings

import lightgbm as lgb
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from optuna.samplers import TPESampler
from sklearn import set_config
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from transformers.climate_cluster_transformer import (
    ClimateClusterTransformer,
    CorrelationFilterTransformer,
)

set_config(transform_output="pandas")

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

DEFAULT_CLUSTER_COUNTS = {"hydrology": 4, "energy": 4, "seasonality": 4}
DEFAULT_CLUSTER_RANGE = (2, 8)
DEFAULT_CORRELATION_THRESHOLD = 0.07
DEFAULT_CORRELATION_THRESHOLD_RANGE = (0.01, 0.15)
DEFAULT_CORRELATION_MIN_FEATURES = 5


def _suggest_feature_params(
    trial, tune_feature_params: bool, correlation_min_features: int
):
    if tune_feature_params:
        cluster_counts = {
            group_name: trial.suggest_int(
                f"{group_name}_clusters",
                DEFAULT_CLUSTER_RANGE[0],
                DEFAULT_CLUSTER_RANGE[1],
            )
            for group_name in DEFAULT_CLUSTER_COUNTS
        }
        correlation_threshold = trial.suggest_float(
            "correlation_threshold",
            DEFAULT_CORRELATION_THRESHOLD_RANGE[0],
            DEFAULT_CORRELATION_THRESHOLD_RANGE[1],
        )
    else:
        cluster_counts = DEFAULT_CLUSTER_COUNTS.copy()
        correlation_threshold = DEFAULT_CORRELATION_THRESHOLD

    return {
        "cluster_counts": cluster_counts,
        "correlation_threshold": correlation_threshold,
        "correlation_min_features": correlation_min_features,
    }


def _build_feature_pipeline_steps(
    trial=None,
    tune_feature_params: bool = True,
    variance_threshold: float = 0.0,
    correlation_min_features: int = DEFAULT_CORRELATION_MIN_FEATURES,
):
    feature_params = _suggest_feature_params(
        trial=trial,
        tune_feature_params=tune_feature_params,
        correlation_min_features=correlation_min_features,
    )

    return [
        ("imputer", SimpleImputer(strategy="median")),
        (
            "clustering",
            ClimateClusterTransformer(
                n_clusters=feature_params["cluster_counts"],
                random_state=42,
                n_init="auto",
            ),
        ),
        ("variance", VarianceThreshold(threshold=variance_threshold)),
        (
            "correlation_filter",
            CorrelationFilterTransformer(
                threshold=feature_params["correlation_threshold"],
                min_features=feature_params["correlation_min_features"],
                verbose=False,
            ),
        ),
    ]


def get_preprocessing_pipeline(
    variance_threshold: float = 0.0,
    tune_feature_params: bool = False,
    correlation_min_features: int = DEFAULT_CORRELATION_MIN_FEATURES,
):
    """Build the shared feature pipeline used by the tuning routines."""
    return Pipeline(
        _build_feature_pipeline_steps(
            trial=None,
            tune_feature_params=tune_feature_params,
            variance_threshold=variance_threshold,
            correlation_min_features=correlation_min_features,
        )
    )


def tune_preprocessing_params(
    X,
    y,
    model_class,
    model_params,
    n_trials=30,
    tune_feature_params: bool = True,
    correlation_min_features: int = DEFAULT_CORRELATION_MIN_FEATURES,
):
    """
    Tune PCA n_components and VarianceThreshold for a given model.

    Parameters:
    -----------
    X : DataFrame - Feature matrix
    y : Series - Target
    model_class : class - sklearn model class
    model_params : dict - parameters for the model
    n_trials : int - number of Optuna trials

    Returns:
    --------
    best_params : dict - best PCA/variance params found
    best_score : float - best F1 score achieved
    """

    def objective(trial):
        # Tune preprocessing parameters
        # n_components = trial.suggest_int("pca_n_components", 5, min(50, X.shape[1]))
        variance_threshold = trial.suggest_float("variance_threshold", 0.0, 0.5)

        # Create model
        model = model_class(**model_params)

        pipeline = Pipeline(
            _build_feature_pipeline_steps(
                trial=trial,
                tune_feature_params=tune_feature_params,
                variance_threshold=variance_threshold,
                correlation_min_features=correlation_min_features,
            )
            + [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=n_components, random_state=42)),
                ("model", model),
            ]
        )

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring="f1")

        return scores.mean()

    sampler = TPESampler(seed=42)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\n[Preprocessing] Best F1: {study.best_value:.4f}")
    print(f"[Preprocessing] Best params: {study.best_params}")

    return study.best_params, study.best_value


def tune_knn_with_preprocessing(
    X,
    y,
    n_trials=30,
    tune_feature_params: bool = True,
    correlation_min_features: int = DEFAULT_CORRELATION_MIN_FEATURES,
):
    """Tune KNN hyperparameters including preprocessing."""

    def objective(trial):
        # Model params
        knn_params = {
            "n_neighbors": trial.suggest_int("n_neighbors", 3, 50),
            "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
            "metric": trial.suggest_categorical("metric", ["euclidean", "manhattan"]),
        }

        # Preprocessing params
        # n_components = trial.suggest_int("pca_n_components", 5, min(50, X.shape[1]))
        variance_threshold = trial.suggest_float("variance_threshold", 0.0, 0.3)

        model = KNeighborsClassifier(**knn_params)

        pipeline = Pipeline(
            _build_feature_pipeline_steps(
                trial=trial,
                tune_feature_params=tune_feature_params,
                variance_threshold=variance_threshold,
                correlation_min_features=correlation_min_features,
            )
            + [("model", model)]
        )

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring="f1")

        return scores.mean()

    sampler = TPESampler(seed=42)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\n[KNN+Preproc] Best F1: {study.best_value:.4f}")
    print(f"[KNN+Preproc] Best params: {study.best_params}")

    return study.best_params, study.best_value


def tune_mlp_with_preprocessing(
    X,
    y,
    n_trials=30,
    tune_feature_params: bool = True,
    correlation_min_features: int = DEFAULT_CORRELATION_MIN_FEATURES,
):
    """Tune MLP hyperparameters including preprocessing."""

    def objective(trial):
        # Model params
        hidden_layer_sizes = trial.suggest_categorical(
            "hidden_layer_sizes",
            [(64,), (128,), (256,), (64, 32), (128, 64), (128, 64, 32), (256, 128)],
        )

        mlp_params = {
            "hidden_layer_sizes": hidden_layer_sizes,
            "activation": trial.suggest_categorical("activation", ["relu", "tanh"]),
            "alpha": trial.suggest_float("alpha", 1e-5, 1e-1, log=True),
            "learning_rate": trial.suggest_categorical(
                "learning_rate", ["constant", "adaptive"]
            ),
            "learning_rate_init": trial.suggest_float(
                "learning_rate_init", 1e-4, 1e-2, log=True
            ),
            "max_iter": 500,
            "early_stopping": True,
            "validation_fraction": 0.1,
            "random_state": 42,
        }

        # Preprocessing params
        # n_components = trial.suggest_int("pca_n_components", 10, min(60, X.shape[1]))
        variance_threshold = trial.suggest_float("variance_threshold", 0.0, 0.3)

        model = MLPClassifier(**mlp_params)

        pipeline = Pipeline(
            _build_feature_pipeline_steps(
                trial=trial,
                tune_feature_params=tune_feature_params,
                variance_threshold=variance_threshold,
                correlation_min_features=correlation_min_features,
            )
            + [("model", model)]
        )

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring="f1")

        return scores.mean()

    sampler = TPESampler(seed=42)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\n[MLP+Preproc] Best F1: {study.best_value:.4f}")
    print(f"[MLP+Preproc] Best params: {study.best_params}")

    return study.best_params, study.best_value


def tune_svc_with_preprocessing(
    X,
    y,
    n_trials=30,
    tune_feature_params: bool = True,
    correlation_min_features: int = DEFAULT_CORRELATION_MIN_FEATURES,
):
    """Tune SVC hyperparameters including preprocessing."""

    def objective(trial):
        # Model params
        svc_params = {
            "C": trial.suggest_float("C", 0.1, 100, log=True),
            "kernel": trial.suggest_categorical("kernel", ["rbf", "poly", "sigmoid"]),
            "gamma": trial.suggest_categorical("gamma", ["scale", "auto"]),
            "probability": True,
            "random_state": 42,
        }

        if svc_params["kernel"] == "poly":
            svc_params["degree"] = trial.suggest_int("degree", 2, 5)

        # Preprocessing params
        # n_components = trial.suggest_int("pca_n_components", 5, min(50, X.shape[1]))
        variance_threshold = trial.suggest_float("variance_threshold", 0.0, 0.3)

        model = SVC(**svc_params)

        pipeline = Pipeline(
            _build_feature_pipeline_steps(
                trial=trial,
                tune_feature_params=tune_feature_params,
                variance_threshold=variance_threshold,
                correlation_min_features=correlation_min_features,
            )
            + [("model", model)]
        )

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring="f1")

        return scores.mean()

    sampler = TPESampler(seed=42)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\n[SVC+Preproc] Best F1: {study.best_value:.4f}")
    print(f"[SVC+Preproc] Best params: {study.best_params}")

    return study.best_params, study.best_value


def tune_knn(
    X,
    y,
    n_trials=30,
    tune_feature_params: bool = True,
    correlation_min_features: int = DEFAULT_CORRELATION_MIN_FEATURES,
):
    """Tune KNN hyperparameters."""

    def objective(trial):
        params = {
            "n_neighbors": trial.suggest_int("n_neighbors", 3, 50),
            "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
            "metric": trial.suggest_categorical(
                "metric", ["euclidean", "manhattan", "minkowski"]
            ),
            "p": trial.suggest_int("p", 1, 3),  # Power parameter for Minkowski
            "leaf_size": trial.suggest_int("leaf_size", 20, 60),
        }

        if params["metric"] != "minkowski":
            del params["p"]

        model = KNeighborsClassifier(**params)

        pipeline = Pipeline(
            _build_feature_pipeline_steps(
                trial=trial,
                tune_feature_params=tune_feature_params,
                variance_threshold=0.0,
                correlation_min_features=correlation_min_features,
            )
            + [("model", model)]
        )

        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring="f1")

        return scores.mean()

    sampler = TPESampler(seed=42)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\n[KNN] Best F1: {study.best_value:.4f}")
    print(f"[KNN] Best params: {study.best_params}")

    return study.best_params, study.best_value


def tune_mlp(
    X,
    y,
    n_trials=30,
    tune_feature_params: bool = True,
    correlation_min_features: int = DEFAULT_CORRELATION_MIN_FEATURES,
):
    """Tune MLP hyperparameters."""

    def objective(trial):
        hidden_layer_sizes = trial.suggest_categorical(
            "hidden_layer_sizes",
            [
                (64,),
                (128,),
                (256,),
                (64, 32),
                (128, 64),
                (128, 64, 32),
                (256, 128),
                (256, 128, 64),
            ],
        )

        params = {
            "hidden_layer_sizes": hidden_layer_sizes,
            "activation": trial.suggest_categorical("activation", ["relu", "tanh"]),
            "alpha": trial.suggest_float("alpha", 1e-5, 1e-1, log=True),
            "learning_rate": trial.suggest_categorical(
                "learning_rate", ["constant", "adaptive"]
            ),
            "learning_rate_init": trial.suggest_float(
                "learning_rate_init", 1e-4, 1e-2, log=True
            ),
            "max_iter": 500,
            "early_stopping": True,
            "validation_fraction": 0.1,
            "n_iter_no_change": 15,
            "random_state": 42,
        }

        model = MLPClassifier(**params)

        pipeline = Pipeline(
            _build_feature_pipeline_steps(
                trial=trial,
                tune_feature_params=tune_feature_params,
                variance_threshold=0.0,
                correlation_min_features=correlation_min_features,
            )
            + [("model", model)]
        )

        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring="f1")

        return scores.mean()

    sampler = TPESampler(seed=42)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\n[MLP] Best F1: {study.best_value:.4f}")
    print(f"[MLP] Best params: {study.best_params}")

    return study.best_params, study.best_value


def tune_svc(
    X,
    y,
    n_trials=30,
    tune_feature_params: bool = True,
    correlation_min_features: int = DEFAULT_CORRELATION_MIN_FEATURES,
):
    """Tune SVC hyperparameters."""

    def objective(trial):
        params = {
            "C": trial.suggest_float("C", 0.1, 100, log=True),
            "kernel": trial.suggest_categorical("kernel", ["rbf", "poly", "sigmoid"]),
            "gamma": trial.suggest_categorical("gamma", ["scale", "auto"]),
            "probability": True,
            "random_state": 42,
        }

        if params["kernel"] == "poly":
            params["degree"] = trial.suggest_int("degree", 2, 5)

        model = SVC(**params)

        pipeline = Pipeline(
            _build_feature_pipeline_steps(
                trial=trial,
                tune_feature_params=tune_feature_params,
                variance_threshold=0.0,
                correlation_min_features=correlation_min_features,
            )
            + [("model", model)]
        )

        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring="f1")

        return scores.mean()

    sampler = TPESampler(seed=42)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\n[SVC] Best F1: {study.best_value:.4f}")
    print(f"[SVC] Best params: {study.best_params}")

    return study.best_params, study.best_value


def tune_lightgbm(
    X,
    y,
    n_trials=30,
    tune_feature_params: bool = True,
    correlation_min_features: int = DEFAULT_CORRELATION_MIN_FEATURES,
):
    """Tune LightGBM hyperparameters."""

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 3, 15),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 20, 100),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "random_state": 42,
            "verbose": -1,
            "n_jobs": -1,
        }

        model = lgb.LGBMClassifier(**params)

        pipeline = Pipeline(
            _build_feature_pipeline_steps(
                trial=trial,
                tune_feature_params=tune_feature_params,
                variance_threshold=0.0,
                correlation_min_features=correlation_min_features,
            )
            + [("model", model)]
        )

        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring="f1")

        return scores.mean()

    sampler = TPESampler(seed=42)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\n[LightGBM] Best F1: {study.best_value:.4f}")
    print(f"[LightGBM] Best params: {study.best_params}")

    return study.best_params, study.best_value


def tune_xgb(
    X,
    y,
    n_trials=30,
    tune_feature_params: bool = True,
    correlation_min_features: int = DEFAULT_CORRELATION_MIN_FEATURES,
):
    """Tune XGBoost hyperparameters."""

    def objective(trial):
        from xgboost import XGBClassifier

        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 3, 15),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "gamma": trial.suggest_float("gamma", 0, 5),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "random_state": 42,
            "eval_metric": "logloss",
            "verbosity": 0,
            "n_jobs": -1,
        }

        model = XGBClassifier(**params)

        pipeline = Pipeline(
            _build_feature_pipeline_steps(
                trial=trial,
                tune_feature_params=tune_feature_params,
                variance_threshold=0.0,
                correlation_min_features=correlation_min_features,
            )
            + [("model", model)]
        )

        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring="f1")

        return scores.mean()

    sampler = TPESampler(seed=42)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\n[XGBoost] Best F1: {study.best_value:.4f}")
    print(f"[XGBoost] Best params: {study.best_params}")

    return study.best_params, study.best_value


def tune_catboost(
    X,
    y,
    n_trials=30,
    tune_feature_params: bool = True,
    correlation_min_features: int = DEFAULT_CORRELATION_MIN_FEATURES,
):
    """Tune CatBoost hyperparameters."""

    def objective(trial):
        params = {
            "iterations": trial.suggest_int("iterations", 100, 500),
            "depth": trial.suggest_int("depth", 4, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-8, 10.0, log=True),
            "border_count": trial.suggest_int("border_count", 32, 255),
            "random_seed": 42,
            "verbose": 0,
            "thread_count": -1,
        }

        model = CatBoostClassifier(**params)

        pipeline = Pipeline(
            _build_feature_pipeline_steps(
                trial=trial,
                tune_feature_params=tune_feature_params,
                variance_threshold=0.0,
                correlation_min_features=correlation_min_features,
            )
            + [("model", model)]
        )

        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring="f1")

        return scores.mean()

    sampler = TPESampler(seed=42)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\n[CatBoost] Best F1: {study.best_value:.4f}")
    print(f"[CatBoost] Best params: {study.best_params}")

    return study.best_params, study.best_value


def tune_randomforest(
    X,
    y,
    n_trials=30,
    tune_feature_params: bool = True,
    correlation_min_features: int = DEFAULT_CORRELATION_MIN_FEATURES,
):
    """Tune RandomForest hyperparameters."""

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 70, 500),
            "max_depth": trial.suggest_int("max_depth", 5, 30),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical(
                "max_features", ["sqrt", "log2", None]
            ),
            "random_state": 42,
            "n_jobs": -1,
        }

        model = RandomForestClassifier(**params)

        pipeline = Pipeline(
            _build_feature_pipeline_steps(
                trial=trial,
                tune_feature_params=tune_feature_params,
                variance_threshold=0.0,
                correlation_min_features=correlation_min_features,
            )
            + [("model", model)]
        )

        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring="f1")

        return scores.mean()

    sampler = TPESampler(seed=42)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\n[RandomForest] Best F1: {study.best_value:.4f}")
    print(f"[RandomForest] Best params: {study.best_params}")

    return study.best_params, study.best_value


def tune_all_models(
    X,
    y,
    n_trials=30,
    tune_feature_params: bool = True,
    correlation_min_features: int = DEFAULT_CORRELATION_MIN_FEATURES,
):
    """Tune all models and return best params for each."""

    results = {}

    print("=" * 60)
    print("HYPERPARAMETER TUNING WITH OPTUNA")
    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Target distribution: {dict(pd.Series(y).value_counts())}")
    print("=" * 60)

    # Phase 1: Best performers (MLP, SVC, KNN)
    print("\n[Phase 1] Tuning best performers...")

    print("\n--- Tuning KNN ---")
    knn_params, knn_score = tune_knn(
        X,
        y,
        n_trials=n_trials,
        tune_feature_params=tune_feature_params,
        correlation_min_features=correlation_min_features,
    )
    results["knn"] = {"params": knn_params, "score": knn_score}

    print("\n--- Tuning MLP ---")
    mlp_params, mlp_score = tune_mlp(
        X,
        y,
        n_trials=n_trials,
        tune_feature_params=tune_feature_params,
        correlation_min_features=correlation_min_features,
    )
    results["mlp"] = {"params": mlp_params, "score": mlp_score}

    print("\n--- Tuning SVC ---")
    svc_params, svc_score = tune_svc(
        X,
        y,
        n_trials=n_trials,
        tune_feature_params=tune_feature_params,
        correlation_min_features=correlation_min_features,
    )
    results["svc"] = {"params": svc_params, "score": svc_score}

    # Phase 2: Gradient boosting models
    print("\n[Phase 2] Tuning gradient boosting models...")

    print("\n--- Tuning LightGBM ---")
    lgb_params, lgb_score = tune_lightgbm(
        X,
        y,
        n_trials=n_trials,
        tune_feature_params=tune_feature_params,
        correlation_min_features=correlation_min_features,
    )
    results["lightgbm"] = {"params": lgb_params, "score": lgb_score}

    print("\n--- Tuning XGBoost ---")
    xgb_params, xgb_score = tune_xgb(
        X,
        y,
        n_trials=n_trials,
        tune_feature_params=tune_feature_params,
        correlation_min_features=correlation_min_features,
    )
    results["xgboost"] = {"params": xgb_params, "score": xgb_score}

    print("\n--- Tuning CatBoost ---")
    cat_params, cat_score = tune_catboost(
        X,
        y,
        n_trials=n_trials,
        tune_feature_params=tune_feature_params,
        correlation_min_features=correlation_min_features,
    )
    if cat_params is not None:
        results["catboost"] = {"params": cat_params, "score": cat_score}

    print("\n--- Tuning RandomForest ---")
    rf_params, rf_score = tune_randomforest(
        X,
        y,
        n_trials=n_trials,
        tune_feature_params=tune_feature_params,
        correlation_min_features=correlation_min_features,
    )
    results["randomforest"] = {"params": rf_params, "score": rf_score}

    # Summary
    print("\n" + "=" * 60)
    print("TUNING COMPLETE - SUMMARY")
    print("=" * 60)

    for model_name, result in sorted(
        results.items(), key=lambda x: x[1]["score"], reverse=True
    ):
        print(f"{model_name.upper()}: F1 = {result['score']:.4f}")

    return results


if __name__ == "__main__":
    print("This module is designed to be imported into the notebook.")
    print("""
Usage:
    from hyperparameter_tuning import tune_all_models, tune_knn, tune_mlp, tune_svc

    # Tune all models
    results = tune_all_models(X, y, n_trials=30)

    # Or tune individual models
    best_knn, knn_score = tune_knn(X, y, n_trials=20)
    best_mlp, mlp_score = tune_mlp(X, y, n_trials=20)
    best_svc, svc_score = tune_svc(X, y, n_trials=20)
""")
