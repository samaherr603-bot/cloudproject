"""Model inference, budget monitoring, alerts and recommendations."""
import math
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from simulator import parse_weekend

MODEL_DIR = Path(__file__).parent / "model"
PRIORITY_CAP = {"High": 10.0, "Standard": 20.0, "Low": 30.0}   # max curtailment (%) per priority
STATUS_LABELS = {
    "critical_high": "Critical high",
    "warning_high": "Warning high",
    "unusual_low": "Unusual low",
    "normal": "Normal",
    "insufficient_history": "Insufficient history",
    "missing": "Missing",
}


# --------------------------------------------------------------------------- model
@st.cache_resource(show_spinner=False)
def load_model():
    """Load the exported bundle and the shared feature code from model/."""
    if str(MODEL_DIR) not in sys.path:
        sys.path.insert(0, str(MODEL_DIR))
    import energy_core
    bundle = joblib.load(MODEL_DIR / "energy_model.joblib")
    return bundle, energy_core


def analyze(df: pd.DataFrame, building: dict) -> dict:
    """Run next-24-hour forecasting and per-reading anomaly classification."""
    bundle, core = load_model()
    required = int(bundle.get("history_hours", 192))
    result = {"ready": False, "table": pd.DataFrame(), "forecast": pd.DataFrame(),
              "hours": 0, "required": required, "message": "No readings recorded yet."}
    if df.empty:
        return result

    series = pd.Series(df["kwh"].to_numpy(dtype=float), index=pd.DatetimeIndex(df["ts"])).sort_index()
    series = series[~series.index.duplicated(keep="last")]
    result["hours"] = int(series.notna().sum())

    out = core.predict_expected(bundle, series, float(building["area_m2"]),
                                parse_weekend(building["weekend_days"]), horizon=24)
    out["actual_kwh"] = series.reindex(out.index)
    last = series.index[-1]
    history = out[out.index <= last].copy()
    future = out[out.index > last].copy()

    statuses = []
    for actual, expected, scale in zip(history["actual_kwh"], history["expected_kwh"], history["scale"]):
        if not np.isfinite(actual):
            statuses.append("missing")
        else:
            statuses.append(core.classify_reading(bundle, actual, expected, scale))
    history["status"] = statuses
    history["deviation_pct"] = (history["actual_kwh"] - history["expected_kwh"]) / history["expected_kwh"] * 100.0

    result["table"] = history
    result["forecast"] = future
    result["ready"] = bool(len(future) == 24 and future["expected_kwh"].notna().all())
    result["message"] = "" if result["ready"] else (
        f"Insufficient history: {result['hours']} hourly readings recorded; at least {required} "
        f"hours (8 days) of continuous readings are required for a full 24-hour forecast."
    )
    return result


def anomaly_counts(table: pd.DataFrame, hours: int = 24) -> dict:
    counts = {"critical_high": 0, "warning_high": 0, "unusual_low": 0}
    if table.empty:
        return counts
    recent = table[table.index > table.index[-1] - pd.Timedelta(hours=hours)]
    for key in counts:
        counts[key] = int((recent["status"] == key).sum())
    return counts


# --------------------------------------------------------------------------- budget
def month_start(now) -> pd.Timestamp:
    return pd.Timestamp(now).replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def budget_status(building: dict, df: pd.DataFrame, now) -> dict:
    ms = month_start(now)
    me = ms + pd.offsets.MonthBegin(1)
    budget = float(building["monthly_budget_kwh"])
    threshold = float(building["warning_threshold_pct"])
    info = {"budget": budget, "threshold": threshold, "mtd": 0.0, "usage_pct": 0.0,
            "daily_rate": float("nan"), "remaining_days": 0.0, "projected": float("nan"),
            "projected_pct": float("nan"), "status": "No data", "remaining": budget}
    if df.empty:
        return info

    ts = pd.DatetimeIndex(df["ts"])
    in_month = (ts >= ms) & (ts < me)
    mtd = float(df.loc[in_month, "kwh"].sum())
    last = ts.max()
    recent = df.tail(168)
    daily_rate = float(recent["kwh"].mean() * 24) if len(recent) >= 24 else float("nan")
    start = max(last + pd.Timedelta(hours=1), ms)
    remaining_days = max(0.0, (me - start).total_seconds() / 86400.0)
    projected = mtd + daily_rate * remaining_days if math.isfinite(daily_rate) else float("nan")

    usage = mtd / budget * 100.0
    if usage >= 100.0:
        status = "Exceeded"
    elif usage >= threshold:
        status = "Warning"
    elif math.isfinite(projected) and projected > budget:
        status = "At risk"
    else:
        status = "Normal"
    info.update(mtd=mtd, usage_pct=usage, daily_rate=daily_rate, remaining_days=remaining_days,
                projected=projected, projected_pct=projected / budget * 100.0 if math.isfinite(projected) else float("nan"),
                status=status, remaining=budget - mtd)
    return info


def benchmark_position(df: pd.DataFrame, building: dict, bs: dict) -> dict:
    """Compare recent intensity and off-hours ratio with the peer benchmarks stored in the model."""
    bundle, _ = load_model()
    bench = bundle.get("benchmarks", {})
    pos = {"intensity": float("nan"), "off_ratio": float("nan"), "band": "Not available",
           "p25": float("nan"), "p50": float("nan"), "p75": float("nan"), "off_p75": float("nan")}
    if math.isfinite(bs["daily_rate"]):
        pos["intensity"] = bs["daily_rate"] / float(building["area_m2"])
    q = bench.get("daily_kwh_per_m2", {})
    pos.update(p25=q.get("p25", float("nan")), p50=q.get("p50", float("nan")), p75=q.get("p75", float("nan")))
    pos["off_p75"] = bench.get("off_hours_ratio", {}).get("p75", float("nan"))
    x = pos["intensity"]
    if math.isfinite(x) and math.isfinite(pos["p25"]):
        pos["band"] = ("Below 25th percentile" if x < pos["p25"] else
                       "25th to 50th percentile" if x < pos["p50"] else
                       "50th to 75th percentile" if x < pos["p75"] else "Above 75th percentile")
    tail = df.tail(336)
    if len(tail) >= 72:
        idx = pd.DatetimeIndex(tail["ts"])
        work = ~np.isin(idx.dayofweek.to_numpy(), parse_weekend(building["weekend_days"]))
        hour = idx.hour.to_numpy()
        busy = work & (hour >= 9) & (hour < 17)
        off = (~work) | (hour >= 22) | (hour < 6)
        values = tail["kwh"].to_numpy(dtype=float)
        if busy.any() and off.any() and values[busy].mean() > 0:
            pos["off_ratio"] = float(values[off].mean() / values[busy].mean())
    return pos


def recommend(building: dict, bs: dict, anomalies: dict, pos: dict):
    """Priority-aware recommendations. Returns (list of text, suggested reduction percent)."""
    name, prio = building["name"], building["priority"]
    cap = PRIORITY_CAP.get(prio, 20.0)
    recs, suggested = [], 0.0
    status = bs["status"]
    remaining_use = bs["daily_rate"] * bs["remaining_days"] if math.isfinite(bs["daily_rate"]) else 0.0
    overrun = max(bs["projected"] - bs["budget"], 0.0) if math.isfinite(bs["projected"]) else 0.0
    needed = overrun / remaining_use * 100.0 if remaining_use > 0 else 0.0

    if status == "Exceeded":
        suggested = cap
        over = bs["mtd"] - bs["budget"]
        if prio == "High":
            recs.append(f"The budget is exceeded by {over:,.0f} kWh. Preserve teaching, laboratory and safety-critical "
                        f"loads; limit curtailment to non-essential loads (up to {cap:.0f}%) and submit a budget revision request.")
        else:
            recs.append(f"The budget is exceeded by {over:,.0f} kWh. Apply the maximum permitted curtailment of "
                        f"{cap:.0f}% of non-essential loads for the remainder of the period.")
    elif status == "Warning":
        suggested = min(max(math.ceil(needed), cap / 2.0), cap)
        recs.append(f"Consumption has reached {bs['usage_pct']:.0f}% of the monthly budget (warning threshold "
                    f"{bs['threshold']:.0f}%). A reduction of about {suggested:.0f}% in non-essential loads is recommended"
                    + (", while preserving critical loads." if prio == "High" else "."))
        if needed > cap:
            recs.append(f"The reduction needed to meet the budget ({needed:.0f}%) exceeds the limit for "
                        f"{prio.lower()} priority ({cap:.0f}%); a budget revision is also advised.")
    elif status == "At risk":
        suggested = min(math.ceil(needed), cap)
        recs.append(f"Projected month-end consumption is {bs['projected']:,.0f} kWh ({bs['projected_pct']:.0f}% of budget). "
                    f"Reducing the remaining consumption by about {needed:.0f}% would restore the budget.")
        if needed > cap:
            recs.append(f"The required reduction exceeds the limit for {prio.lower()} priority ({cap:.0f}%); "
                        f"apply the permitted maximum and request a budget review.")
    elif status == "Normal":
        recs.append("No action required: consumption and the month-end projection are within the budget.")
    else:
        recs.append("No readings are available. Seed or enter hourly readings to enable monitoring.")

    if anomalies["critical_high"]:
        recs.append(f"{anomalies['critical_high']} critical high reading(s) in the last 24 hours: inspect HVAC, "
                    f"lighting schedules and equipment faults in {name}.")
    if anomalies["warning_high"]:
        recs.append(f"{anomalies['warning_high']} warning-level high reading(s) in the last 24 hours: review recent "
                    f"changes in operation of {name}.")
    if anomalies["unusual_low"]:
        recs.append(f"{anomalies['unusual_low']} unusually low reading(s) in the last 24 hours: verify the meter and data transmission.")
    if math.isfinite(pos["intensity"]) and math.isfinite(pos["p75"]) and pos["intensity"] > pos["p75"]:
        recs.append(f"Daily intensity ({pos['intensity']:.3f} kWh/m2) is above the 75th percentile of the peer benchmark "
                    f"({pos['p75']:.3f} kWh/m2); an energy audit is advisable.")
    if math.isfinite(pos["off_ratio"]) and math.isfinite(pos["off_p75"]) and pos["off_ratio"] > pos["off_p75"]:
        recs.append(f"The off-hours to working-hours load ratio ({pos['off_ratio']:.2f}) is above the 75th percentile of peers "
                    f"({pos['off_p75']:.2f}); review night and weekend operating schedules.")
    return recs, float(suggested)


def control_savings(df: pd.DataFrame) -> float:
    """Energy avoided (kWh) through simulated control commands, from the stored control factor."""
    if df.empty:
        return 0.0
    d = df[df["control_factor"] < 0.9999]
    if d.empty:
        return 0.0
    return float((d["kwh"] / d["control_factor"] - d["kwh"]).sum())


def evaluate_building(building: dict, df: pd.DataFrame, now) -> dict:
    analysis = analyze(df, building)
    bs = budget_status(building, df, now)
    anomalies = anomaly_counts(analysis["table"], 24)
    pos = benchmark_position(df, building, bs)
    recs, suggested = recommend(building, bs, anomalies, pos)
    return {"b": building, "df": df, "bs": bs, "an": analysis, "anom": anomalies,
            "pos": pos, "recs": recs, "suggested": suggested, "saved_kwh": control_savings(df)}


def collect_alerts(items: list) -> pd.DataFrame:
    rows = []
    for it in items:
        name, bs, a = it["b"]["name"], it["bs"], it["anom"]
        if bs["status"] == "Exceeded":
            rows.append((name, "Budget", "Critical", f"Budget exceeded: {bs['usage_pct']:.0f}% used."))
        elif bs["status"] == "Warning":
            rows.append((name, "Budget", "Warning", f"{bs['usage_pct']:.0f}% of budget used (threshold {bs['threshold']:.0f}%)."))
        elif bs["status"] == "At risk":
            rows.append((name, "Budget", "Warning", f"Projected {bs['projected_pct']:.0f}% of budget at month end."))
        if a["critical_high"]:
            rows.append((name, "Anomaly", "Critical", f"{a['critical_high']} critical high reading(s) in the last 24 hours."))
        if a["warning_high"]:
            rows.append((name, "Anomaly", "Warning", f"{a['warning_high']} warning high reading(s) in the last 24 hours."))
        if a["unusual_low"]:
            rows.append((name, "Anomaly", "Notice", f"{a['unusual_low']} unusually low reading(s) in the last 24 hours."))
    return pd.DataFrame(rows, columns=["Building", "Type", "Severity", "Detail"])
