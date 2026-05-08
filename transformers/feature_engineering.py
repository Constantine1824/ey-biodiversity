"""
feature_engineering.py
======================
Advanced feature engineering for biodiversity classification.
Creates temporal statistics, seasonal contrasts, and additional bioclim-like features
from TerraClimate monthly data.

Usage:
    from feature_engineering import add_temporal_stats, add_seasonal_contrast, add_additional_bioclim
    df = add_temporal_stats(df)
    df = add_seasonal_contrast(df)
    df = add_additional_bioclim(df)
"""

import numpy as np
import pandas as pd

# ── Base variables ─────────────────────────────────────────────────────────────────
BASE_VARIABLES = [
    "aet",
    "def",
    "pdsi",
    "pet",
    "ppt",
    "q",
    "soil",
    "srad",
    "swe",
    "tmax",
    "tmin",
    "vap",
    "vpd",
    "ws",
]

# Southern hemisphere month indices for each season
SUMMER_MONTHS = [12, 1, 2]  # Dec, Jan, Feb
WINTER_MONTHS = [6, 7, 8]  # Jun, Jul, Aug
AUTUMN_MONTHS = [3, 4, 5]  # Mar, Apr, May
SPRING_MONTHS = [9, 10, 11]  # Sep, Oct, Nov


# Month index (1-based) to 0-based array index
def _month_idx(month):
    return month - 1


# ── Helpers ─────────────────────────────────────────────────────────────────────────


def _get_monthly_cols(df, var):
    """Return list of column names for a variable's 12 months."""
    return [f"{var}_{m}" for m in range(1, 13)]


def _monthly_array(df, var):
    """Return (n_samples, 12) array for a variable."""
    cols = _get_monthly_cols(df, var)
    if not all(c in df.columns for c in cols):
        return None
    return df[cols].values.astype(float)


def _seasonal_mean(monthly_arr, month_list):
    """Calculate mean for given months (1-based)."""
    indices = [_month_idx(m) for m in month_list]
    return monthly_arr[:, indices].mean(axis=1)


# ── Temporal Statistical Features ───────────────────────────────────────────────


def add_temporal_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add temporal statistical features for each variable.

    Features per variable:
    - min, max, range, std, cv (coefficient of variation)

    Returns DataFrame with new features appended.
    """
    df = df.copy()
    new_features = []

    for var in BASE_VARIABLES:
        arr = _monthly_array(df, var)
        if arr is None:
            continue

        mean_vals = arr.mean(axis=1)
        std_vals = arr.std(axis=1)
        min_vals = arr.min(axis=1)
        max_vals = arr.max(axis=1)

        # Coefficient of variation (handle division by zero)
        cv_vals = np.where(mean_vals > 0, std_vals / (mean_vals + 1e-6), 0)
        range_vals = max_vals - min_vals

        # Add features
        df[f"{var}_tmin"] = min_vals
        df[f"{var}_tmax"] = max_vals
        df[f"{var}_trange"] = range_vals
        df[f"{var}_tstd"] = std_vals
        df[f"{var}_tcv"] = cv_vals

        new_features.extend(
            [f"{var}_tmin", f"{var}_tmax", f"{var}_trange", f"{var}_tstd", f"{var}_tcv"]
        )

    print(f"[OK] Added temporal stats: {len(new_features)} features")
    return df


def add_seasonal_contrast(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add seasonal contrast features for each variable.

    For Southern Hemisphere:
    - Summer: Dec, Jan, Feb (months 12, 1, 2)
    - Winter: Jun, Jul, Aug (months 6, 7, 8)

    Features per variable:
    - summer_mean, winter_mean, season_contrast, season_ratio
    """
    df = df.copy()
    new_features = []

    for var in BASE_VARIABLES:
        arr = _monthly_array(df, var)
        if arr is None:
            continue

        summer = _seasonal_mean(arr, SUMMER_MONTHS)
        winter = _seasonal_mean(arr, WINTER_MONTHS)

        # Contrast and ratio (handle division by zero)
        contrast = summer - winter
        ratio = np.where(winter > 0, summer / (winter + 1e-6), 0)

        df[f"{var}_summer"] = summer
        df[f"{var}_winter"] = winter
        df[f"{var}_season_contrast"] = contrast
        df[f"{var}_season_ratio"] = ratio

        new_features.extend(
            [
                f"{var}_summer",
                f"{var}_winter",
                f"{var}_season_contrast",
                f"{var}_season_ratio",
            ]
        )

    print(f"[OK] Added seasonal contrast: {len(new_features)} features")
    return df


# ── Additional Bioclim-Like Features ──────────────────────────────────────────────


def add_additional_bioclim(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add additional domain-specific features for frog habitat suitability.

    Features:
    - ppt_as_snow: Precipitation during months with tmin < 0
    - frost_days: Count of months with tmin < 0
    - growing_season: Months with mean temp > 10°C
    - heat_stress_days: Months with tmax > 35°C
    - moisture_stress: Count of months with ppt < 10mm
    - ppt_wetness_ratio: Ratio of wettest to driest month precipitation
    - aridity_index: Annual ppt / (annual pet + epsilon)
    """
    df = df.copy()
    new_features = []

    # Get temperature and precipitation arrays
    tmax_arr = _monthly_array(df, "tmax")
    tmin_arr = _monthly_array(df, "tmin")
    ppt_arr = _monthly_array(df, "ppt")
    pet_arr = _monthly_array(df, "pet")

    # 1. Precipitation as snow (months where tmin < 0)
    if tmin_arr is not None and ppt_arr is not None:
        frost_mask = tmin_arr < 0
        ppt_as_snow = (ppt_arr * frost_mask).sum(axis=1)
        frost_days = frost_mask.sum(axis=1)
        df["ppt_as_snow"] = ppt_as_snow
        df["frost_days"] = frost_days
        new_features.extend(["ppt_as_snow", "frost_days"])

    # 2. Growing season (months where tmean > 10°C)
    if tmax_arr is not None and tmin_arr is not None:
        tmean_arr = (tmax_arr + tmin_arr) / 2
        growing_season = (tmean_arr > 10).sum(axis=1)
        df["growing_season"] = growing_season
        new_features.append("growing_season")

    # 3. Heat stress days (months where tmax > 35°C)
    if tmax_arr is not None:
        heat_stress_days = (tmax_arr > 35).sum(axis=1)
        df["heat_stress_days"] = heat_stress_days
        new_features.append("heat_stress_days")

    # 4. Moisture stress (months with ppt < 10mm)
    if ppt_arr is not None:
        moisture_stress = (ppt_arr < 10).sum(axis=1)
        df["moisture_stress"] = moisture_stress
        new_features.append("moisture_stress")

    # 5. Precipitation wetness ratio (wettest / driest month)
    if ppt_arr is not None:
        ppt_max = ppt_arr.max(axis=1)
        ppt_min = ppt_arr.min(axis=1)
        wetness_ratio = np.where(ppt_min > 0, ppt_max / (ppt_min + 1e-6), 0)
        df["ppt_wetness_ratio"] = wetness_ratio
        new_features.append("ppt_wetness_ratio")

    # 6. Aridity index (annual ppt / annual pet)
    if ppt_arr is not None and pet_arr is not None:
        ann_ppt = ppt_arr.sum(axis=1)
        ann_pet = pet_arr.sum(axis=1)
        aridity_index = np.where(ann_pet > 0, ann_ppt / (ann_pet + 1e-6), 0)
        df["aridity_index"] = aridity_index
        new_features.append("aridity_index")

    # 7. Mean temperature (for reference)
    if tmax_arr is not None and tmin_arr is not None:
        tmean_arr = (tmax_arr + tmin_arr) / 2
        df["tmean_ann"] = tmean_arr.mean(axis=1)
        new_features.append("tmean_ann")

    print(f"[OK] Added additional bioclim: {len(new_features)} features")
    return df


# ── Variable-Specific Bioclim Features ──────────────────────────────────────────


def add_variable_bioclim(df: pd.DataFrame, var: str) -> pd.DataFrame:
    """
    Derive BIO-style features for a specific variable.

    Features:
    - {var}_bio_mean: Annual mean
    - {var}_bio_min: Annual minimum
    - {var}_bio_max: Annual maximum
    - {var}_bio_range: Range (max - min)
    - {var}_bio_std: Standard deviation
    - {var}_bio_seasonality: Coefficient of variation * 100
    - {var}_bio_wettest: Value in wettest quarter
    - {var}_bio_driest: Value in driest quarter
    - {var}_bio_warmest: Value in warmest quarter
    - {var}_bio_coldest: Value in coldest quarter
    """
    df = df.copy()
    arr = _monthly_array(df, var)

    if arr is None:
        print(f"⚠ Variable {var} not found, skipping")
        return df

    # Basic stats
    df[f"{var}_bio_mean"] = arr.mean(axis=1)
    df[f"{var}_bio_min"] = arr.min(axis=1)
    df[f"{var}_bio_max"] = arr.max(axis=1)
    df[f"{var}_bio_range"] = arr.max(axis=1) - arr.min(axis=1)
    df[f"{var}_bio_std"] = arr.std(axis=1)

    # Seasonality (coefficient of variation)
    mean_val = arr.mean(axis=1)
    std_val = arr.std(axis=1)
    df[f"{var}_bio_seasonality"] = np.where(
        mean_val > 0, (std_val / (mean_val + 1e-6)) * 100, 0
    )

    # Get quarterly sums (using rolling 3-month windows)
    quarterly = np.zeros((arr.shape[0], 12))
    for i in range(12):
        idx = [i % 12, (i + 1) % 12, (i + 2) % 12]
        quarterly[:, i] = arr[:, idx].sum(axis=1)

    # Quarterly indices
    wettest_q_idx = quarterly.argmax(axis=1)
    driest_q_idx = quarterly.argmin(axis=1)

    # For temperature-based quarters, use temperature array
    if var in ["tmax", "tmin"]:
        tmax_arr = _monthly_array(df, "tmax")
        tmin_arr = _monthly_array(df, "tmin")
        if tmax_arr is not None and tmin_arr is not None:
            tmean_q = np.zeros((tmax_arr.shape[0], 12))
            tmean_arr = (tmax_arr + tmin_arr) / 2
            for i in range(12):
                idx = [i % 12, (i + 1) % 12, (i + 2) % 12]
                tmean_q[:, i] = tmean_arr[:, idx].mean(axis=1)
            warmest_q_idx = tmean_q.argmax(axis=1)
            coldest_q_idx = tmean_q.argmin(axis=1)
        else:
            warmest_q_idx = wettest_q_idx
            coldest_q_idx = driest_q_idx
    else:
        warmest_q_idx = wettest_q_idx
        coldest_q_idx = driest_q_idx

    # Quarterly values
    df[f"{var}_bio_wettest"] = quarterly[np.arange(len(df)), wettest_q_idx]
    df[f"{var}_bio_driest"] = quarterly[np.arange(len(df)), driest_q_idx]
    df[f"{var}_bio_warmest"] = quarterly[np.arange(len(df)), warmest_q_idx]
    df[f"{var}_bio_coldest"] = quarterly[np.arange(len(df)), coldest_q_idx]

    return df


def add_all_variable_bioclim(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply add_variable_bioclim to all base variables.
    """
    new_count = 0
    for var in BASE_VARIABLES:
        df = add_variable_bioclim(df, var)
        new_count += 10  # 10 features per variable

    print(f"[OK] Added variable bioclim: {new_count} features")
    return df


# ── Main Pipeline ─────────────────────────────────────────────────────────────────


def add_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all feature engineering steps in sequence.

    1. Temporal statistics (min, max, range, std, cv)
    2. Seasonal contrast (summer, winter, contrast, ratio)
    3. Additional bioclim-like features
    4. Variable-specific bioclim features

    Returns DataFrame with all new features.
    """
    print(f"Starting feature engineering on {len(df)} samples...")

    df = add_temporal_stats(df)
    df = add_seasonal_contrast(df)
    df = add_additional_bioclim(df)
    df = add_all_variable_bioclim(df)

    print(f"\n[OK] Complete! New shape: {df.shape}")
    return df


# ── Quick Test ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    np.random.seed(42)
    n = 5

    # Create dummy data
    dummy = {}
    for var in BASE_VARIABLES:
        for m in range(1, 13):
            if var in ["tmax", "tmin"]:
                dummy[f"{var}_{m}"] = np.random.uniform(5, 35, n)
            elif var == "ppt":
                dummy[f"{var}_{m}"] = np.random.uniform(0, 150, n)
            else:
                dummy[f"{var}_{m}"] = np.random.uniform(10, 100, n)

    test_df = pd.DataFrame(dummy)
    result = add_all_features(test_df)

    # Show new columns
    new_cols = [
        c
        for c in result.columns
        if any(
            x in c
            for x in [
                "_tmin",
                "_tmax",
                "_trange",
                "_tcv",
                "_summer",
                "_winter",
                "_season_",
                "_bio_",
                "frost_",
                "growing_",
                "heat_",
                "moisture_",
                "wetness",
                "aridity",
                "tmean_ann",
                "ppt_as",
            ]
        )
    ]
    print(f"\nTotal new features: {len(new_cols)}")
    print(f"New columns: {new_cols[:20]}...")  # Show first 20
