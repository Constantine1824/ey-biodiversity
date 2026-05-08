import numpy as np
from sklearn.model_selection import StratifiedKFold


def refit_on_full_data(models: dict, X, y):
    """Refit all pipelines on the complete training set."""
    for name, pipeline in models.items():
        print(f"  Refitting {name}...")
        pipeline.fit(X, y)


def predict_weighted(models: dict, weights: dict, X) -> np.ndarray:
    """Weighted average of predicted probabilities, then argmax."""
    ensemble_proba = sum(
        weights[name] * pipeline.predict_proba(X) for name, pipeline in models.items()
    )
    return np.argmax(ensemble_proba, axis=1)


def generate_oof_probas(
    models: dict, X, y, n_splits: int = 3, random_state: int = 42
) -> dict:
    """Generate out-of-fold predicted probabilities for each model."""
    n_classes = len(np.unique(y))
    oof = {name: np.zeros((len(X), n_classes)) for name in models}
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        print(f"  Fold {fold}/{n_splits}")
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train = y.iloc[train_idx]

        for name, pipeline in models.items():
            pipeline.fit(X_train, y_train)
            oof[name][val_idx] = pipeline.predict_proba(X_val)

    return oof
