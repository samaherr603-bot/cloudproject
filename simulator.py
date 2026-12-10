"""Realistic hourly electricity simulator for university buildings.

Load model (kWh per hour):
    base load (always on) + daytime load (bell curve centred at 12:00)
    x working-day activity (25 % on weekend days)
    x mild seasonal factor x daily random factor x autocorrelated hourly noise
    x control factor (product of (1 - reduction) of every active control command)
"""
import numpy as np
import pandas as pd

COMMAND_TYPES = [
    "Reduce non-essential loads",
    "Reduce HVAC load",
    "Reduce lighting load",
]


def parse_weekend(value) -> tuple:
    return tuple(int(x) for x in str(value).split(","))


def default_profile(area_m2: float) -> tuple:
    """Default simulator parameters (base, peak) in kWh per hour from the floor area."""
    return round(0.006 * float(area_m2), 2), round(0.012 * float(area_m2), 2)


def control_factors(index: pd.DatetimeIndex, commands) -> np.ndarray:
    """Multiplicative load factor for each hour, given active control commands."""
    factor = np.ones(len(index))
    for c in commands or []:
        start, end = pd.Timestamp(c["applies_from"]), pd.Timestamp(c["applies_until"])
        mask = (index >= start) & (index < end)
        factor[mask] *= 1.0 - float(c["reduction_pct"]) / 100.0
    return factor


def generate_readings(building, index, commands=None, fault_multiplier: float = 1.0,
                      fault_hours: int = 0) -> pd.DataFrame:
    """Simulate hourly kWh for `index` (hour starts). Returns columns ts, kwh, control_factor.
    A fault multiplies the last `fault_hours` generated values (after control is applied)."""
    idx = pd.DatetimeIndex(index)
    n = len(idx)
    bid = int(building["id"])
    base = float(building["sim_base_kwh"])
    peak = float(building["sim_peak_kwh"])
    weekend = parse_weekend(building["weekend_days"])

    hour = idx.hour.to_numpy()
    working = ~np.isin(idx.dayofweek.to_numpy(), weekend)
    shape = np.exp(-(((hour - 12.0) / 4.5) ** 2))
    activity = np.where(working, 1.0, 0.25)
    season = 1.0 + 0.15 * np.cos(2 * np.pi * (idx.dayofyear.to_numpy() - 200) / 365.0)

    # Daily factor: deterministic for each (building, date), so batches stay consistent.
    days = idx.normalize()
    unique_days = days.unique()
    day_value = {
        d: np.random.default_rng([bid, int(d.value // 86_400_000_000_000)]).lognormal(0.0, 0.05)
        for d in unique_days
    }
    day_factor = np.array([day_value[d] for d in days])

    seed = (bid * 1_000_003 + int(idx[0].value // 3_600_000_000_000)) % (2 ** 32)
    rng = np.random.default_rng(seed)
    noise = np.zeros(n)
    state = 0.0
    for i in range(n):
        state = 0.7 * state + rng.normal(0.0, 0.03)
        noise[i] = state

    level = (base + peak * shape * activity) * season * day_factor * (1.0 + noise)
    factor = control_factors(idx, commands)
    kwh = np.clip(level * factor, 0.0, None)
    if fault_multiplier != 1.0 and fault_hours > 0:
        kwh[-int(fault_hours):] *= float(fault_multiplier)
    return pd.DataFrame({"ts": idx, "kwh": np.round(kwh, 3), "control_factor": factor})
