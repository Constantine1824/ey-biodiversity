"""
Feature Ablation Testing for Biodiversity Classification
=========================================================
Tests each feature category separately to determine which actually helps.
"""

import warnings

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")


# Define feature categories based on naming patterns
FEATURE_CATEGORIES = {
    "bioclim": lambda cols: [
        c for c in cols if c.startswith("bio") or c.startswith("dom")
    ],
    "temporal_stats": lambda cols: [
        c
        for c in cols
        if any(x in c for x in ["_tmin", "_tmax", "_trange", "_tstd", "_tcv"])
        and not c.startswith("bio")
    ],
    "seasonal_contrast": lambda cols: [
        c for c in cols if any(x in c for x in ["_summer", "_winter", "_season_"])
    ],
    "variable_bioclim": lambda cols: [
        c for c in cols if "_bio_" in c and not c.startswith("bio")
    ],
    "additional_bioclim": lambda cols: [
        c
        for c in cols
        if c
        in [
            "ppt_as_snow",
            "frost_days",
            "growing_season",
            "heat_stress_days",
            "moisture_stress",
            "ppt_wetness_ratio",
            "aridity_index",
            "tmean_ann",
        ]
    ],
}


def get_category_features(df, category):
    """Get feature names for a category."""
    cols = df.columns.tolist()
    return FEATURE_CATEGORIES[category](cols)


def evaluate_category(X, y, feature_names, model_name="LogisticRegression"):
    """Evaluate a specific feature set with a model."""
    X_subset = X[feature_names].copy()

    # Drop rows with all NaN
    valid_mask = ~X_subset.isna().all(axis=1)
    X_subset = X_subset[valid_mask]
    y_subset = y[valid_mask]

    if len(X_subset) < 100:
        return None

    # Simple pipeline
    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=min(20, X_subset.shape[1], len(y_subset) // 10))),
            ("model", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
        ]
    )

    try:
        scores = cross_val_score(pipeline, X_subset, y_subset, cv=5, scoring="f1")
        return scores.mean(), scores.std()
    except:
        return None


def run_ablation_test(X, y):
    """
    Run ablation test on all feature categories.

    Returns a DataFrame with results for each category and combinations.
    """
    results = []

    print("=" * 60)
    print("FEATURE ABLATION TEST")
    print("=" * 60)

    # Test individual categories
    print("\n[1] Testing individual categories...")
    for category in FEATURE_CATEGORIES.keys():
        features = get_category_features(X, category)
        if len(features) == 0:
            print(f"  {category}: No features found")
            continue

        result = evaluate_category(X, y, features)
        if result:
            mean_f1, std_f1 = result
            print(
                f"  {category}: {mean_f1:.4f} +- {std_f1:.4f} ({len(features)} features)"
            )
            results.append(
                {
                    "Category": category,
                    "Features": len(features),
                    "F1_Mean": mean_f1,
                    "F1_Std": std_f1,
                }
            )

    # Test original bioclim only
    print("\n[2] Testing original bioclim (BIO1-BIO19 + domain)...")
    bioclim_features = get_category_features(X, "bioclim")
    result = evaluate_category(X, y, bioclim_features)
    if result:
        mean_f1, std_f1 = result
        print(
            f"  bioclim_original: {mean_f1:.4f} +- {std_f1:.4f} ({len(bioclim_features)} features)"
        )
        results.append(
            {
                "Category": "bioclim_original",
                "Features": len(bioclim_features),
                "F1_Mean": mean_f1,
                "F1_Std": std_f1,
            }
        )

    # Test combinations
    print("\n[3] Testing combinations...")

    # Original + temporal
    combo1 = bioclim_features + get_category_features(X, "temporal_stats")
    result = evaluate_category(X, y, combo1)
    if result:
        mean_f1, std_f1 = result
        print(
            f"  bioclim + temporal: {mean_f1:.4f} +- {std_f1:.4f} ({len(combo1)} features)"
        )
        results.append(
            {
                "Category": "bioclim + temporal",
                "Features": len(combo1),
                "F1_Mean": mean_f1,
                "F1_Std": std_f1,
            }
        )

    # Original + seasonal
    combo2 = bioclim_features + get_category_features(X, "seasonal_contrast")
    result = evaluate_category(X, y, combo2)
    if result:
        mean_f1, std_f1 = result
        print(
            f"  bioclim + seasonal: {mean_f1:.4f} +- {std_f1:.4f} ({len(combo2)} features)"
        )
        results.append(
            {
                "Category": "bioclim + seasonal",
                "Features": len(combo2),
                "F1_Mean": mean_f1,
                "F1_Std": std_f1,
            }
        )

    # Original + variable bioclim
    combo3 = bioclim_features + get_category_features(X, "variable_bioclim")
    result = evaluate_category(X, y, combo3)
    if result:
        mean_f1, std_f1 = result
        print(
            f"  bioclim + var_bioclim: {mean_f1:.4f} +- {std_f1:.4f} ({len(combo3)} features)"
        )
        results.append(
            {
                "Category": "bioclim + var_bioclim",
                "Features": len(combo3),
                "F1_Mean": mean_f1,
                "F1_Std": std_f1,
            }
        )

    # All new features (temporal + seasonal + variable_bioclim + additional)
    new_features = (
        get_category_features(X, "temporal_stats")
        + get_category_features(X, "seasonal_contrast")
        + get_category_features(X, "variable_bioclim")
        + get_category_features(X, "additional_bioclim")
    )
    result = evaluate_category(X, y, new_features)
    if result:
        mean_f1, std_f1 = result
        print(
            f"  all_new_features: {mean_f1:.4f} +- {std_f1:.4f} ({len(new_features)} features)"
        )
        results.append(
            {
                "Category": "all_new_only",
                "Features": len(new_features),
                "F1_Mean": mean_f1,
                "F1_Std": std_f1,
            }
        )

    # All features
    result = evaluate_category(X, y, X.columns.tolist())
    if result:
        mean_f1, std_f1 = result
        print(f"  all_features: {mean_f1:.4f} +- {std_f1:.4f} ({X.shape[1]} features)")
        results.append(
            {
                "Category": "all_features",
                "Features": X.shape[1],
                "F1_Mean": mean_f1,
                "F1_Std": std_f1,
            }
        )

    return pd.DataFrame(results)


def compare_models_with_features(X, y, feature_set, model_names=None):
    """Compare multiple models on a specific feature set."""
    if model_names is None:
        model_names = [
            "LogisticRegression",
            "SVC",
            "KNN",
            "MLPClassifier",
            "LGBMClassifier",
            "XGBClassifier",
        ]

    models = {
        "LogisticRegression": LogisticRegression(C=1.0, max_iter=1000, random_state=42),
        "SVC": SVC(C=1.0, kernel="rbf", probability=True, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=15),
        "MLPClassifier": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            max_iter=300,
            early_stopping=True,
            random_state=42,
        ),
        "LGBMClassifier": LGBMClassifier(n_estimators=200, random_state=42, verbose=-1),
        "XGBClassifier": XGBClassifier(
            n_estimators=200, learning_rate=0.05, random_state=42, verbosity=0
        ),
    }

    X_subset = X[feature_set].copy()
    valid_mask = ~X_subset.isna().all(axis=1)
    X_subset = X_subset[valid_mask]
    y_subset = y[valid_mask]

    print(
        f"\nComparing models on {len(feature_set)} features ({len(X_subset)} samples)..."
    )
    results = []

    for name in model_names:
        pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "pca",
                    PCA(n_components=min(30, X_subset.shape[1], len(y_subset) // 10)),
                ),
                ("model", models[name]),
            ]
        )

        try:
            scores = cross_val_score(pipeline, X_subset, y_subset, cv=5, scoring="f1")
            print(f"  {name}: {scores.mean():.4f} +- {scores.std():.4f}")
            results.append(
                {"Model": name, "F1_Mean": scores.mean(), "F1_Std": scores.std()}
            )
        except Exception as e:
            print(f"  {name}: FAILED - {str(e)[:50]}")

    return pd.DataFrame(results)


if __name__ == "__main__":
    print("This module is designed to be imported into the notebook.")
    print("Usage:")
    print("  from ablation_test import run_ablation_test, compare_models_with_features")
    print("  results = run_ablation_test(X, y)")
    print("  model_comparison = compare_models_with_features(X, y, feature_list)")
