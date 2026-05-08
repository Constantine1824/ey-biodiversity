"""
climate_cluster_transformer.py
==============================
Reusable scikit-learn transformers for this biodiversity workflow.

Included:
1. CorrelationFilterTransformer
   - selects columns whose correlation with the binary target exceeds a threshold
2. ClimateClusterTransformer
   - clusters climate features in three thematic groups and appends cluster ids
     plus centroid distances

The climate clustering transformer can work either on annual mean columns that
already exist (`aet`, `pet`, `def`, `soil`, `q`, `pdsi`, `tmax`, `tmin`,
`srad`) or derive them from monthly TerraClimate columns (`var_1` ... `var_12`).
"""

from collections.abc import Mapping

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted


class CorrelationFilterTransformer(BaseEstimator, TransformerMixin):
    """Select features whose absolute correlation with y exceeds a threshold."""

    def __init__(
        self,
        threshold: float = 0.07,
        min_features: int = 1,
        verbose: bool = False,
    ) -> None:
        self.threshold = threshold
        self.min_features = min_features
        self.verbose = verbose

    def fit(self, X: pd.DataFrame | np.ndarray, y) -> "CorrelationFilterTransformer":
        if y is None:
            raise ValueError("CorrelationFilterTransformer.fit requires y.")

        frame = self._coerce_frame(X, fit_stage=True)
        target = pd.Series(
            np.asarray(y).reshape(-1),
            index=frame.index,
            name="target",
        ).astype(float)

        if len(target) != len(frame):
            raise ValueError(
                "X and y have inconsistent lengths in CorrelationFilterTransformer.fit."
            )

        self.feature_names_in_ = np.array(frame.columns, dtype=object)
        numeric_frame = frame.apply(pd.to_numeric, errors="coerce")
        correlations = numeric_frame.corrwith(target).fillna(0.0)
        valid_feature_mask = numeric_frame.nunique(dropna=True).fillna(0) > 1
        valid_correlations = correlations[valid_feature_mask]

        self.correlations_ = correlations
        self.used_fallback_ = False
        self.selected_features_ = correlations[
            correlations.abs() > float(self.threshold)
        ].index.to_list()

        if len(self.selected_features_) < int(self.min_features):
            ranked = valid_correlations.abs().sort_values(ascending=False)
            if ranked.empty:
                ranked = correlations.abs().sort_values(ascending=False)

            keep_count = min(max(int(self.min_features), 1), len(ranked))
            self.selected_features_ = ranked.head(keep_count).index.to_list()
            self.used_fallback_ = True

        if self.verbose:
            print(
                "Correlation filter: "
                f"{len(self.selected_features_)}/{frame.shape[1]} features kept"
            )
            if self.used_fallback_:
                print(
                    "Correlation filter fallback used: "
                    f"kept top {len(self.selected_features_)} features by absolute correlation"
                )
            print(self.selected_features_)

        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        check_is_fitted(
            self, ["feature_names_in_", "selected_features_", "correlations_"]
        )
        frame = self._coerce_frame(X, fit_stage=False)

        missing = [
            name for name in self.selected_features_ if name not in frame.columns
        ]
        if missing:
            raise ValueError(f"Input is missing columns selected during fit: {missing}")

        return frame.loc[:, self.selected_features_].copy()

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        check_is_fitted(self, ["selected_features_"])
        return np.array(self.selected_features_, dtype=object)

    def get_support(self, indices: bool = False):
        check_is_fitted(self, ["feature_names_in_", "selected_features_"])
        mask = np.isin(self.feature_names_in_, self.selected_features_)
        if indices:
            return np.flatnonzero(mask)
        return mask

    def _coerce_frame(
        self, X: pd.DataFrame | np.ndarray, fit_stage: bool
    ) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X

        if isinstance(X, np.ndarray):
            if X.ndim != 2:
                raise ValueError("Expected a 2D array.")

            if fit_stage:
                columns = [f"x{i}" for i in range(X.shape[1])]
            else:
                if X.shape[1] != len(self.feature_names_in_):
                    raise ValueError(
                        "Input array does not match the feature count seen during fit."
                    )
                columns = list(self.feature_names_in_)

            return pd.DataFrame(X, columns=columns)

        raise TypeError(
            "CorrelationFilterTransformer expects a pandas DataFrame or numpy array."
        )


class ClimateClusterTransformer(BaseEstimator, TransformerMixin):
    """Append regime-cluster features for hydrology, energy, and seasonality."""

    GROUP_NAMES = ("hydrology", "energy", "seasonality")

    def __init__(
        self,
        n_clusters: int | Mapping[str, int] = 4,
        random_state: int = 42,
        n_init: int | str = "auto",
        impute_strategy: str = "median",
        scale: bool = True,
        epsilon: float = 1e-6,
    ) -> None:
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.n_init = n_init
        self.impute_strategy = impute_strategy
        self.scale = scale
        self.epsilon = epsilon

    def fit(self, X: pd.DataFrame | np.ndarray, y=None):
        frame = self._coerce_frame(X, fit_stage=True)

        self.feature_names_in_ = np.array(frame.columns, dtype=object)
        self.group_models_ = {}
        self.group_feature_names_ = {}
        self.added_feature_names_ = []

        for group_name in self.GROUP_NAMES:
            group_frame = self._build_group_frame(frame, group_name)
            cluster_count = self._resolve_cluster_count(group_name)

            imputer = SimpleImputer(strategy=self.impute_strategy)
            matrix = imputer.fit_transform(group_frame)

            scaler = None
            if self.scale:
                scaler = StandardScaler()
                matrix = scaler.fit_transform(matrix)

            kmeans = KMeans(
                n_clusters=cluster_count,
                random_state=self.random_state,
                n_init=self.n_init,
            )
            kmeans.fit(matrix)

            self.group_models_[group_name] = {
                "imputer": imputer,
                "scaler": scaler,
                "kmeans": kmeans,
            }
            self.group_feature_names_[group_name] = list(group_frame.columns)
            self.added_feature_names_.extend(self._output_columns_for_group(group_name))

        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        check_is_fitted(
            self, ["group_models_", "feature_names_in_", "added_feature_names_"]
        )
        frame = self._coerce_frame(X, fit_stage=False)
        transformed = frame.copy()

        for group_name in self.GROUP_NAMES:
            group_frame = self._build_group_frame(
                frame,
                group_name,
                expected_features=self.group_feature_names_[group_name],
            )
            state = self.group_models_[group_name]

            matrix = state["imputer"].transform(group_frame)
            if state["scaler"] is not None:
                matrix = state["scaler"].transform(matrix)

            labels = state["kmeans"].predict(matrix).astype(int)
            distances = state["kmeans"].transform(matrix)
            distances = distances.values

            transformed[f"{group_name}_cluster_id"] = labels
            for idx in range(distances.shape[1]):
                transformed[f"{group_name}_cluster_dist_{idx}"] = distances[:, idx]

        return transformed

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        check_is_fitted(self, ["feature_names_in_", "added_feature_names_"])
        if input_features is None:
            input_features = self.feature_names_in_
        return np.array(list(input_features) + self.added_feature_names_, dtype=object)

    def _coerce_frame(
        self, X: pd.DataFrame | np.ndarray, fit_stage: bool
    ) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X

        if isinstance(X, np.ndarray):
            if fit_stage:
                raise TypeError(
                    "ClimateClusterTransformer.fit expects a pandas DataFrame so "
                    "feature names are available."
                )

            if X.shape[1] != len(self.feature_names_in_):
                raise ValueError(
                    "Input array does not match the feature count seen during fit."
                )

            return pd.DataFrame(X, columns=self.feature_names_in_)

        raise TypeError(
            "ClimateClusterTransformer expects a pandas DataFrame or numpy array."
        )

    def _resolve_cluster_count(self, group_name: str) -> int:
        if isinstance(self.n_clusters, Mapping):
            cluster_count = int(self.n_clusters[group_name])
        else:
            cluster_count = int(self.n_clusters)
        return cluster_count

    def _output_columns_for_group(self, group_name: str) -> list[str]:
        cluster_count = self._resolve_cluster_count(group_name)
        columns = [f"{group_name}_cluster_id"]
        columns.extend(
            f"{group_name}_cluster_dist_{idx}" for idx in range(cluster_count)
        )
        return columns

    def _build_group_frame(
        self,
        frame: pd.DataFrame,
        group_name: str,
        expected_features: list[str] | None = None,
    ) -> pd.DataFrame:
        if group_name == "hydrology":
            candidates = self._available_feature_map(
                aet_pet_ratio=self._safe_ratio(
                    self._annual_mean_if_available(frame, "aet"),
                    self._annual_mean_if_available(frame, "pet"),
                ),
                def_ann_mean=self._annual_mean_if_available(frame, "def"),
                soil_ann_mean=self._annual_mean_if_available(frame, "soil"),
                q_ann_mean=self._annual_mean_if_available(frame, "q"),
                pdsi_ann_mean=self._annual_mean_if_available(frame, "pdsi"),
            )
            return self._finalize_group_frame(
                frame.index, group_name, candidates, expected_features
            )

        if group_name == "energy":
            candidates = self._available_feature_map(
                tmax_ann_mean=self._annual_mean_if_available(frame, "tmax"),
                tmin_ann_mean=self._annual_mean_if_available(frame, "tmin"),
                srad_ann_mean=self._annual_mean_if_available(frame, "srad"),
            )
            return self._finalize_group_frame(
                frame.index, group_name, candidates, expected_features
            )

        if group_name == "seasonality":
            candidates = self._available_feature_map(
                ppt_monthly_cv=self._monthly_cv_if_available(frame, "ppt"),
                def_monthly_cv=self._monthly_cv_if_available(frame, "def"),
                temp_annual_range=self._annual_temperature_range_if_available(frame),
                soil_wet_fraction=self._soil_wet_fraction_if_available(frame),
            )
            return self._finalize_group_frame(
                frame.index, group_name, candidates, expected_features
            )

        raise ValueError(f"Unknown group '{group_name}'.")

    def _annual_mean(self, frame: pd.DataFrame, var_name: str) -> pd.Series:
        if var_name in frame.columns:
            return pd.to_numeric(frame[var_name], errors="coerce")

        monthly = self._monthly_frame(frame, var_name)
        return monthly.mean(axis=1)

    def _annual_mean_if_available(
        self, frame: pd.DataFrame, var_name: str
    ) -> pd.Series | None:
        if var_name in frame.columns:
            return pd.to_numeric(frame[var_name], errors="coerce")

        monthly = self._monthly_frame(frame, var_name, allow_missing=True)
        if monthly is None:
            return None
        return monthly.mean(axis=1)

    def _monthly_cv(self, frame: pd.DataFrame, var_name: str) -> pd.Series:
        precomputed_name = f"{var_name}_tcv"
        if precomputed_name in frame.columns:
            return pd.to_numeric(frame[precomputed_name], errors="coerce")

        monthly = self._monthly_frame(frame, var_name)
        mean_vals = monthly.mean(axis=1).abs()
        std_vals = monthly.std(axis=1)
        return std_vals / np.maximum(mean_vals, self.epsilon)

    def _monthly_cv_if_available(
        self, frame: pd.DataFrame, var_name: str
    ) -> pd.Series | None:
        precomputed_name = f"{var_name}_tcv"
        if precomputed_name in frame.columns:
            return pd.to_numeric(frame[precomputed_name], errors="coerce")

        monthly = self._monthly_frame(frame, var_name, allow_missing=True)
        if monthly is None:
            return None

        mean_vals = monthly.mean(axis=1).abs()
        std_vals = monthly.std(axis=1)
        return std_vals / np.maximum(mean_vals, self.epsilon)

    def _annual_temperature_range(self, frame: pd.DataFrame) -> pd.Series:
        for column_name in ("bio7_temp_annual_range", "dom_temp_range"):
            if column_name in frame.columns:
                return pd.to_numeric(frame[column_name], errors="coerce")

        tmax_monthly = self._monthly_frame(frame, "tmax")
        tmin_monthly = self._monthly_frame(frame, "tmin")
        return tmax_monthly.max(axis=1) - tmin_monthly.min(axis=1)

    def _annual_temperature_range_if_available(
        self, frame: pd.DataFrame
    ) -> pd.Series | None:
        for column_name in ("bio7_temp_annual_range", "dom_temp_range", "tmax_trange"):
            if column_name in frame.columns:
                return pd.to_numeric(frame[column_name], errors="coerce")

        tmax_monthly = self._monthly_frame(frame, "tmax", allow_missing=True)
        tmin_monthly = self._monthly_frame(frame, "tmin", allow_missing=True)
        if tmax_monthly is None or tmin_monthly is None:
            return None
        return tmax_monthly.max(axis=1) - tmin_monthly.min(axis=1)

    def _soil_wet_fraction(self, frame: pd.DataFrame) -> pd.Series:
        for column_name in ("soil_wet_fraction", "soil_wet_season_fraction"):
            if column_name in frame.columns:
                return pd.to_numeric(frame[column_name], errors="coerce")

        soil_monthly = self._monthly_frame(frame, "soil")
        soil_median = soil_monthly.median(axis=1)
        return soil_monthly.gt(soil_median, axis=0).mean(axis=1)

    def _soil_wet_fraction_if_available(self, frame: pd.DataFrame) -> pd.Series | None:
        for column_name in ("soil_wet_fraction", "soil_wet_season_fraction"):
            if column_name in frame.columns:
                return pd.to_numeric(frame[column_name], errors="coerce")

        soil_monthly = self._monthly_frame(frame, "soil", allow_missing=True)
        if soil_monthly is None:
            return None

        soil_median = soil_monthly.median(axis=1)
        return soil_monthly.gt(soil_median, axis=0).mean(axis=1)

    def _monthly_frame(
        self, frame: pd.DataFrame, var_name: str, allow_missing: bool = False
    ) -> pd.DataFrame | None:
        columns = [f"{var_name}_{month}" for month in range(1, 13)]
        missing = [column for column in columns if column not in frame.columns]

        if missing:
            if allow_missing:
                return None
            raise ValueError(
                f"Missing columns for '{var_name}'. Expected annual mean column "
                f"'{var_name}' or monthly columns {columns}."
            )

        return frame[columns].apply(pd.to_numeric, errors="coerce")

    def _safe_ratio(
        self, numerator: pd.Series | None, denominator: pd.Series | None
    ) -> pd.Series | None:
        if numerator is None or denominator is None:
            return None

        numerator_vals = numerator.to_numpy(dtype=float)
        denominator_vals = denominator.to_numpy(dtype=float)
        ratio = numerator_vals / np.where(
            np.abs(denominator_vals) > self.epsilon,
            denominator_vals,
            np.nan,
        )
        return pd.Series(ratio, index=numerator.index, name="ratio")

    def _available_feature_map(
        self, **feature_map: pd.Series | None
    ) -> dict[str, pd.Series]:
        return {
            feature_name: values
            for feature_name, values in feature_map.items()
            if values is not None
        }

    def _finalize_group_frame(
        self,
        index: pd.Index,
        group_name: str,
        candidates: dict[str, pd.Series],
        expected_features: list[str] | None,
    ) -> pd.DataFrame:
        if expected_features is not None:
            missing = [
                feature_name
                for feature_name in expected_features
                if feature_name not in candidates
            ]
            if missing:
                raise ValueError(
                    f"Missing derived features for group '{group_name}' during transform: "
                    f"{missing}"
                )
            selected = {name: candidates[name] for name in expected_features}
        else:
            if not candidates:
                raise ValueError(
                    f"No usable features available for group '{group_name}'. "
                    "Run the cluster transformer before aggressive column selection, "
                    "or precompute the required inputs."
                )
            selected = candidates

        return pd.DataFrame(selected, index=index)


def add_climate_cluster_features(
    df: pd.DataFrame,
    n_clusters: int | Mapping[str, int] = 4,
    random_state: int = 42,
    n_init: int | str = "auto",
    impute_strategy: str = "median",
    scale: bool = True,
    epsilon: float = 1e-6,
) -> pd.DataFrame:
    """Convenience wrapper for one-off feature materialization."""

    transformer = ClimateClusterTransformer(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=n_init,
        impute_strategy=impute_strategy,
        scale=scale,
        epsilon=epsilon,
    )
    return transformer.fit_transform(df)


def apply_correlation_filter(
    df: pd.DataFrame,
    y,
    threshold: float = 0.07,
    min_features: int = 1,
    verbose: bool = False,
) -> pd.DataFrame:
    """Convenience wrapper for one-off correlation-based feature selection."""

    transformer = CorrelationFilterTransformer(
        threshold=threshold,
        min_features=min_features,
        verbose=verbose,
    )
    return transformer.fit_transform(df, y)
