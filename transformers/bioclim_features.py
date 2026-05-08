"""
bioclim_features.py
====================
Derives BIO1-BIO19 style bioclimatic variables + domain features
from TerraClimate monthly data.

Expected input columns (per row = one location/sample):
    tmax_1 ... tmax_12   (monthly max temperature, °C * 10 or °C — see note)
    tmin_1 ... tmin_12   (monthly min temperature)
    ppt_1  ... ppt_12    (monthly precipitation, mm)
    pet_1  ... pet_12    (monthly potential evapotranspiration, mm)  ← for domain features

NOTE: TerraClimate tmax/tmin are in °C. If your extraction scaled them
      (e.g. ×10), divide by 10 before passing in.

Usage:
    from bioclim_features import add_bioclim_features
    df = add_bioclim_features(df)
"""

import numpy as np
import pandas as pd


# ── helpers ────────────────────────────────────────────────────────────────────

def _monthly(df, var):
    """Return (n_samples, 12) array for a TerraClimate variable."""
    cols = [f"{var}_{m}" for m in range(1, 13)]
    return df[cols].values.astype(float)


def _quarter_sum(monthly_arr):
    """
    For each of the 12 possible 3-month windows (circular),
    return an (n, 12) array of rolling 3-month sums.
    """
    n = monthly_arr.shape[0]
    result = np.zeros((n, 12))
    for i in range(12):
        idx = [i % 12, (i + 1) % 12, (i + 2) % 12]
        result[:, i] = monthly_arr[:, idx].sum(axis=1)
    return result


def _quarter_mean(monthly_arr):
    """Rolling 3-month means, same shape as _quarter_sum."""
    n = monthly_arr.shape[0]
    result = np.zeros((n, 12))
    for i in range(12):
        idx = [i % 12, (i + 1) % 12, (i + 2) % 12]
        result[:, i] = monthly_arr[:, idx].mean(axis=1)
    return result


# ── main function ───────────────────────────────────────────────────────────────

def add_bioclim_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute bioclimatic (BIO1-BIO19) + domain-derived features
    and append them to df. Returns a new DataFrame.
    """
    df = df.copy()

    # ── raw monthly arrays ──────────────────────────────────────────────────
    tmax = _monthly(df, "tmax")          # (n, 12)
    tmin = _monthly(df, "tmin")          # (n, 12)
    ppt  = _monthly(df, "ppt")           # (n, 12)

    # PET is optional — used only for domain features
    has_pet = all(f"pet_{m}" in df.columns for m in range(1, 13))
    if has_pet:
        pet = _monthly(df, "pet")        # (n, 12)

    tmean = (tmax + tmin) / 2.0          # monthly mean temp

    # ── quarterly arrays ────────────────────────────────────────────────────
    ppt_q   = _quarter_sum(ppt)          # 3-month precip sums
    tmean_q = _quarter_mean(tmean)       # 3-month mean temps

    # ── BIO1–BIO11: temperature variables ───────────────────────────────────

    # BIO1 — Annual Mean Temperature
    df["bio1_ann_mean_temp"] = tmean.mean(axis=1)

    # BIO2 — Mean Diurnal Range (mean of monthly [tmax - tmin])
    df["bio2_diurnal_range"] = (tmax - tmin).mean(axis=1)

    # BIO3 — Isothermality (BIO2 / BIO7 × 100)
    temp_ann_range = tmax.max(axis=1) - tmin.min(axis=1)   # BIO7 preview
    df["bio3_isothermality"] = (df["bio2_diurnal_range"] / temp_ann_range) * 100

    # BIO4 — Temperature Seasonality (std of monthly means × 100)
    df["bio4_temp_seasonality"] = tmean.std(axis=1) * 100

    # BIO5 — Max Temperature of Warmest Month
    df["bio5_tmax_warmest"] = tmax.max(axis=1)

    # BIO6 — Min Temperature of Coldest Month
    df["bio6_tmin_coldest"] = tmin.min(axis=1)

    # BIO7 — Temperature Annual Range (BIO5 - BIO6)
    df["bio7_temp_annual_range"] = df["bio5_tmax_warmest"] - df["bio6_tmin_coldest"]

    # BIO8 — Mean Temperature of Wettest Quarter
    wettest_q_idx = ppt_q.argmax(axis=1)
    df["bio8_tmean_wettest_q"] = tmean_q[np.arange(len(df)), wettest_q_idx]

    # BIO9 — Mean Temperature of Driest Quarter
    driest_q_idx = ppt_q.argmin(axis=1)
    df["bio9_tmean_driest_q"] = tmean_q[np.arange(len(df)), driest_q_idx]

    # BIO10 — Mean Temperature of Warmest Quarter
    warmest_q_idx = tmean_q.argmax(axis=1)
    df["bio10_tmean_warmest_q"] = tmean_q[np.arange(len(df)), warmest_q_idx]

    # BIO11 — Mean Temperature of Coldest Quarter
    coldest_q_idx = tmean_q.argmin(axis=1)
    df["bio11_tmean_coldest_q"] = tmean_q[np.arange(len(df)), coldest_q_idx]

    # ── BIO12–BIO19: precipitation variables ────────────────────────────────

    # BIO12 — Annual Precipitation
    df["bio12_ann_precip"] = ppt.sum(axis=1)

    # BIO13 — Precipitation of Wettest Month
    df["bio13_ppt_wettest_month"] = ppt.max(axis=1)

    # BIO14 — Precipitation of Driest Month
    df["bio14_ppt_driest_month"] = ppt.min(axis=1)

    # BIO15 — Precipitation Seasonality (CV of monthly precip)
    ppt_mean = ppt.mean(axis=1)
    ppt_std  = ppt.std(axis=1)
    # avoid division by zero for very dry locations
    df["bio15_ppt_seasonality"] = np.where(
        ppt_mean > 0, (ppt_std / (ppt_mean + 1)) * 100, 0
    )

    # BIO16 — Precipitation of Wettest Quarter
    df["bio16_ppt_wettest_q"] = ppt_q.max(axis=1)

    # BIO17 — Precipitation of Driest Quarter
    df["bio17_ppt_driest_q"] = ppt_q.min(axis=1)

    # BIO18 — Precipitation of Warmest Quarter
    df["bio18_ppt_warmest_q"] = ppt_q[np.arange(len(df)), warmest_q_idx]

    # BIO19 — Precipitation of Coldest Quarter
    df["bio19_ppt_coldest_q"] = ppt_q[np.arange(len(df)), coldest_q_idx]

    # ── Domain-derived features ─────────────────────────────────────────────
    # These go beyond standard BIO variables and capture ecophysiological
    # stress relevant to amphibian habitat suitability.

    ann_ppt = df["bio12_ann_precip"].values
    ann_pet = pet.sum(axis=1) if has_pet else None

    # 1. Water Balance (P - PET): positive = humid, negative = arid
    if has_pet:
        df["dom_water_balance"] = ann_ppt - ann_pet

    # 2. Aridity Index (P / PET): < 0.5 = arid, > 0.65 = humid
    if has_pet:
        df["dom_aridity_index"] = np.where(
            ann_pet > 0, ann_ppt / (ann_pet + 1e-6), np.nan
        )

    # 3. ET Ratio (PET / P): how much of rainfall is "demanded" by atmosphere
    if has_pet:
        df["dom_et_ratio"] = np.where(
            ann_ppt > 0, ann_pet / (ann_ppt + 1e-6), np.nan
        )

    # 4. Heat-Drought Index: tmax of warmest month × (1 - aridity_index)
    #    High value = hot AND dry = hostile for frogs
    if has_pet:
        df["dom_heat_drought_idx"] = (
            df["bio5_tmax_warmest"] * (1 - df["dom_aridity_index"].clip(0, 2))
        )

    # 5. Temperature Annual Range (alias for easy reference)
    df["dom_temp_range"] = df["bio7_temp_annual_range"]

    # 6. Continentality: large range + low precip = continental climate
    df["dom_continentality"] = df["bio7_temp_annual_range"] / (
        df["bio12_ann_precip"] + 1
    )

    # 7. Wet season intensity: wettest quarter precip / annual precip
    #    Frogs often time breeding to wet season pulses
    df["dom_wet_season_intensity"] = df["bio16_ppt_wettest_q"] / (ann_ppt + 1)

    # 8. Thermal stress for ectotherms: how extreme is the coldest month?
    df["dom_cold_stress"] = df["bio6_tmin_coldest"].clip(upper=0).abs()
    # (captures sub-zero cold exposure; 0 if tmin coldest >= 0)

    print(f"✓ Added bioclim + domain features. New shape: {df.shape}")
    new_cols = [c for c in df.columns if c.startswith("bio") or c.startswith("dom")]
    print(f"  Total new features: {len(new_cols)}")
    print(f"  Features: {new_cols}")

    return df


# ── quick sanity check ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Simulate a small DataFrame with TerraClimate-style columns
    np.random.seed(42)
    n = 5
    dummy = {}
    for m in range(1, 13):
        dummy[f"tmax_{m}"] = np.random.uniform(15, 35, n)
        dummy[f"tmin_{m}"] = np.random.uniform(5, 20, n)
        dummy[f"ppt_{m}"]  = np.random.uniform(0, 150, n)
        dummy[f"pet_{m}"]  = np.random.uniform(50, 180, n)

    test_df = pd.DataFrame(dummy)
    result  = add_bioclim_features(test_df)

    bio_cols = [c for c in result.columns if c.startswith("bio") or c.startswith("dom")]
    print("\nSample output:")
    print(result[bio_cols].round(2).to_string())
