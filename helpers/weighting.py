import numpy as np
import optuna
from sklearn.metrics import f1_score

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _weighted_average(oof_probas: dict, weights: dict) -> np.ndarray:
    return sum(weights[name] * oof_probas[name] for name in weights)


def _objective(trial, oof_probas: dict, y, model_names: list) -> float:
    raw_weights = {name: trial.suggest_float(name, 0.0, 1.0) for name in model_names}
    total = sum(raw_weights.values())
    weights = {name: w / total for name, w in raw_weights.items()}

    ensemble_oof = _weighted_average(oof_probas, weights)
    ensemble_pred = np.argmax(ensemble_oof, axis=1)
    return f1_score(y, ensemble_pred)


def optimize_weights(oof_probas: dict, y, n_trials: int = 200) -> dict:
    """Find optimal per-model weights via Optuna on OOF probabilities."""
    model_names = list(oof_probas.keys())

    study = optuna.create_study(direction="maximize")
    study.optimize(
        lambda trial: _objective(trial, oof_probas, y, model_names),
        n_trials=n_trials,
        show_progress_bar=True,
    )

    raw = {name: study.best_params[name] for name in model_names}
    total = sum(raw.values())
    best_weights = {name: w / total for name, w in raw.items()}

    print("\nBest weights:")
    for name, w in sorted(best_weights.items(), key=lambda x: -x[1]):
        print(f"  {name}: {w:.4f}")
    print(f"  CV score: {study.best_value:.4f}")

    return best_weights
