"""Feature engineering and inference shared by training and the web app."""
import numpy as np
import pandas as pd

HISTORY_HOURS = 192   # 8 days of hourly readings give a complete feature window

FEATURES = ["lag24", "lag48", "lag168", "same_hour_week", "mean_prev_day", "std_week",
            "hour_sin", "hour_cos", "workday", "workday_lag24", "workday_lag168",
            "log_area", "log_intensity"]


def make_features(kwh, area_m2, weekend_days=(5, 6)):
    """kwh: hourly Series with a DatetimeIndex (NaN = missing or future).
    weekend_days: Monday=0. Use (5, 6) for Sat-Sun and (4, 5) for Fri-Sat.
    Returns the features plus 'scale' (average of the previous week, in kWh)."""
    kwh = kwh.sort_index().asfreq("h")
    past = kwh.shift(24)
    scale = past.rolling(168, min_periods=120).mean()
    scale = scale.where(scale >= 1.0)          # too small to normalise safely
    lags = pd.concat([kwh.shift(24 * k) for k in range(1, 8)], axis=1)
    same_hour = lags.mean(axis=1).where(lags.count(axis=1) >= 4)

    f = pd.DataFrame(index=kwh.index)
    for name, hours in (("lag24", 24), ("lag48", 48), ("lag168", 168)):
        f[name] = kwh.shift(hours).fillna(same_hour) / scale
    f["same_hour_week"] = same_hour / scale
    f["mean_prev_day"] = past.rolling(24, min_periods=18).mean() / scale
    f["std_week"] = past.rolling(168, min_periods=120).std() / scale
    f["hour_sin"] = np.sin(2 * np.pi * f.index.hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * f.index.hour / 24)
    for name, hours in (("workday", 0), ("workday_lag24", 24), ("workday_lag168", 168)):
        days = (f.index - pd.Timedelta(hours=hours)).dayofweek
        f[name] = (~days.isin(list(weekend_days))).astype(int)
    f["log_area"] = np.log(area_m2)
    f["log_intensity"] = np.log(scale / area_m2)
    f["scale"] = scale
    return f


def predict_expected(bundle, history, area_m2, weekend_days=(4, 5), horizon=24):
    """history: hourly kWh Series. Returns expected kWh for the history and the
    next `horizon` hours (max 24). NaN where there is not enough history."""
    if not 0 <= horizon <= 24:
        raise ValueError("horizon must be between 0 and 24 hours")
    history = history.sort_index().asfreq("h")
    index = pd.date_range(history.index[0], history.index[-1] + pd.Timedelta(hours=horizon), freq="h")
    f = make_features(history.reindex(index), area_m2, weekend_days)
    ok = f[bundle["features"] + ["scale"]].notna().all(axis=1)
    out = pd.DataFrame({"expected_kwh": np.nan, "scale": f["scale"]}, index=index)
    if ok.any():
        ratio = np.clip(bundle["model"].predict(f.loc[ok, bundle["features"]]), 0, None)
        out.loc[ok, "expected_kwh"] = ratio * f.loc[ok, "scale"]
    return out


def classify_reading(bundle, actual_kwh, expected_kwh, scale):
    """Compares a reading with the forecast using thresholds from validation data."""
    if not np.isfinite(expected_kwh) or not np.isfinite(scale):
        return "insufficient_history"
    r = (actual_kwh - expected_kwh) / scale
    t = bundle["thresholds"]
    if r > t["critical_high"]:
        return "critical_high"
    if r > t["warning_high"]:
        return "warning_high"
    if r < t["unusual_low"]:
        return "unusual_low"
    return "normal"
