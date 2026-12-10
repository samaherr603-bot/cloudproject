"""Cloud-Based Analysis and Intelligent Management of Electricity Consumption
in University Buildings Using Machine Learning - Streamlit application."""
import hmac
import math
import time as pytime
from datetime import datetime, time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analytics as an
import db
import simulator as sim

TITLE = ("Cloud-Based Analysis and Intelligent Management of Electricity Consumption "
         "in University Buildings Using Machine Learning")
PAGES = ["Main Dashboard", "Buildings", "Data Input and Monitoring", "Energy Management",
         "Reports and Analytics"]
PRIORITY_LABEL = {"High": "High Priority", "Standard": "Standard Priority", "Low": "Low Priority"}
PRIORITIES = ["High", "Standard", "Low"]

st.set_page_config(page_title="Electricity Management System", layout="wide")


# --------------------------------------------------------------------------- helpers
def finite(x) -> bool:
    return x is not None and isinstance(x, (int, float, np.floating)) and math.isfinite(float(x))


def num(x, digits=0):
    return round(float(x), digits) if finite(x) else None


def is_admin() -> bool:
    return bool(st.session_state.get("is_admin", False))


def actor() -> str:
    return "administrator" if is_admin() else "viewer"


def flash(kind: str, message: str):
    st.session_state["flash"] = (kind, message)


def show_flash():
    item = st.session_state.pop("flash", None)
    if item:
        kind, message = item
        {"success": st.success, "error": st.error, "warning": st.warning}.get(kind, st.info)(message)


def style_fig(fig, title, ytitle=None, height=360):
    fig.update_layout(template="simple_white", title=title, height=height,
                      margin=dict(l=50, r=20, t=50, b=40),
                      legend=dict(orientation="h", yanchor="top", y=-0.18))
    if ytitle:
        fig.update_yaxes(title=ytitle)
    return fig


def format_commands(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["ID", "Building", "Command", "Duration (h)", "Applies from",
                                     "Applies until", "Status", "Issued by", "Note", "Issued at"])
    return pd.DataFrame({
        "ID": df["id"],
        "Building": df["building"],
        "Command": [f"{t} by {p:g}%" for t, p in zip(df["command_type"], df["reduction_pct"])],
        "Duration (h)": df["duration_hours"],
        "Applies from": df["applies_from"],
        "Applies until": df["applies_until"],
        "Status": df["status"].str.capitalize(),
        "Issued by": df["issued_by"],
        "Note": df["note"],
        "Issued at": df["created_at"],
    })


def building_selector(items, key):
    names = [it["b"]["name"] for it in items]
    choice = st.selectbox("Select building", names, key=key)
    return next(it for it in items if it["b"]["name"] == choice)


@st.cache_data(ttl=30, show_spinner="Running model inference")
def compute_portfolio():
    now = db.now_local()
    month_start = an.month_start(now).to_pydatetime()
    items = []
    for b in db.list_buildings().to_dict("records"):
        df = db.get_readings(int(b["id"]), month_start)
        items.append(an.evaluate_building(b, df, now))
    return items


# --------------------------------------------------------------------------- start-up
try:
    db.init_db()
except Exception as exc:  # noqa: BLE001
    st.error("The database connection failed. Check the [database] url in the Streamlit secrets "
             "and that the Neon project is active.")
    st.code(f"{type(exc).__name__}: {exc}")
    st.stop()

try:
    BUNDLE, _CORE = an.load_model()
except Exception as exc:  # noqa: BLE001
    st.error("The model could not be loaded from the model/ folder. Check that energy_model.joblib and "
             "energy_core.py are present and that the library versions match model/requirements-model.txt.")
    st.code(f"{type(exc).__name__}: {exc}")
    st.stop()

if pytime.time() - st.session_state.get("last_refresh", 0) > 30:
    db.refresh_command_status()
    st.session_state["last_refresh"] = pytime.time()

# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### Electricity Management System")
    page = st.radio("Navigation", PAGES, label_visibility="collapsed")
    st.divider()
    if is_admin():
        st.write("Role: **Administrator**")
        if st.button("Sign out"):
            st.session_state["is_admin"] = False
            st.rerun()
    else:
        st.write("Role: **Viewer**")
        with st.form("login_form"):
            password = st.text_input("Administrator password", type="password")
            if st.form_submit_button("Sign in"):
                expected = str(st.secrets.get("app", {}).get("admin_password", ""))
                if expected and hmac.compare_digest(password.encode(), expected.encode()):
                    st.session_state["is_admin"] = True
                    st.rerun()
                else:
                    st.error("Incorrect password.")
    st.divider()
    st.caption(f"System time (Asia/Baghdad): {db.now_local():%Y-%m-%d %H:%M}")
    st.caption(f"Model: {BUNDLE.get('model_name', 'n/a')} (scikit-learn {BUNDLE.get('sklearn_version', 'n/a')})")


# --------------------------------------------------------------------------- page: dashboard
def page_dashboard(items):
    st.title(TITLE)
    st.caption("Operational monitoring, day-ahead forecasting and simulated control of electricity consumption. "
               "Budgets are monthly; all figures use readings recorded in this system.")
    st.header("Main Dashboard")
    if not items:
        st.info("No buildings are registered.")
        return

    total_mtd = sum(i["bs"]["mtd"] for i in items)
    total_budget = sum(i["bs"]["budget"] for i in items)
    alerts = an.collect_alerts(items)
    cols = st.columns(5)
    cols[0].metric("Consumption, month to date", f"{total_mtd:,.0f} kWh")
    cols[1].metric("Total monthly budget", f"{total_budget:,.0f} kWh")
    cols[2].metric("Remaining budget", f"{total_budget - total_mtd:,.0f} kWh")
    cols[3].metric("Active alerts", f"{len(alerts)}")
    cols[4].metric("Buildings", f"{len(items)}")

    st.subheader("Building status")
    rows = []
    for it in items:
        b, bs, a = it["b"], it["bs"], it["an"]
        forecast_total = a["forecast"]["expected_kwh"].sum() if a["ready"] else float("nan")
        rows.append({
            "Building": b["name"], "Priority": PRIORITY_LABEL[b["priority"]],
            "Month to date (kWh)": num(bs["mtd"]), "Monthly budget (kWh)": num(bs["budget"]),
            "Budget used (%)": num(bs["usage_pct"], 1), "Projected month end (%)": num(bs["projected_pct"], 1),
            "Budget status": bs["status"], "Forecast, next 24 h (kWh)": num(forecast_total),
            "Anomalous readings, 24 h": int(sum(it["anom"].values())),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    if any(not it["an"]["ready"] for it in items):
        st.caption("A forecast is shown only when at least 8 days of hourly history exist for the building. "
                   "Use the simulator on the Data Input page to seed history.")

    st.subheader("Active alerts")
    if alerts.empty:
        st.write("No active alerts.")
    else:
        st.dataframe(alerts, hide_index=True)

    left, right = st.columns(2)
    fig = go.Figure()
    fig.add_bar(x=[i["b"]["name"] for i in items], y=[i["bs"]["mtd"] for i in items], name="Month to date")
    fig.add_bar(x=[i["b"]["name"] for i in items], y=[i["bs"]["budget"] for i in items], name="Monthly budget")
    fig.update_layout(barmode="group")
    left.plotly_chart(style_fig(fig, "Consumption against budget", "kWh"), key="dash_budget")

    fig = go.Figure()
    for it in items:
        d = it["df"].tail(168)
        if not d.empty:
            fig.add_scatter(x=d["ts"], y=d["kwh"], mode="lines", name=it["b"]["name"])
    right.plotly_chart(style_fig(fig, "Hourly consumption, last 7 days", "kWh per hour"), key="dash_hourly")

    fig = go.Figure()
    shown = 0
    for it in items:
        f = it["an"]["forecast"]
        if it["an"]["ready"]:
            fig.add_scatter(x=f.index, y=f["expected_kwh"], mode="lines+markers", name=it["b"]["name"])
            shown += 1
    if shown:
        st.plotly_chart(style_fig(fig, "Forecast of expected consumption, next 24 hours", "kWh per hour"),
                        key="dash_forecast")

    st.subheader("Recent control actions")
    commands = db.list_commands(5)
    if commands.empty:
        st.write("No control commands have been issued.")
    else:
        st.dataframe(format_commands(commands), hide_index=True)


# --------------------------------------------------------------------------- page: buildings
def page_buildings(items):
    st.header("Buildings")
    if not items:
        st.info("No buildings are registered.")
    else:
        it = building_selector(items, "bld_select")
        b, df, bs, a = it["b"], it["df"], it["bs"], it["an"]

        st.subheader("Profile")
        c = st.columns(5)
        c[0].metric("Priority", PRIORITY_LABEL[b["priority"]])
        c[1].metric("Floor area", f"{b['area_m2']:,.0f} m2")
        c[2].metric("Monthly budget", f"{bs['budget']:,.0f} kWh")
        c[3].metric("Warning threshold", f"{bs['threshold']:.0f}%")
        c[4].metric("Weekend days", "Friday-Saturday" if str(b["weekend_days"]) == "4,5" else "Saturday-Sunday")

        st.subheader("Current against budgeted consumption")
        c = st.columns(4)
        c[0].metric("Month to date", f"{bs['mtd']:,.0f} kWh")
        c[1].metric("Budget used", f"{bs['usage_pct']:.1f}%")
        c[2].metric("Projected month end", f"{bs['projected']:,.0f} kWh" if finite(bs["projected"]) else "n/a")
        c[3].metric("Budget status", bs["status"])
        st.progress(min(max(bs["usage_pct"] / 100.0, 0.0), 1.0))
        if bs["status"] == "Exceeded":
            st.error("The monthly budget has been exceeded.")
        elif bs["status"] == "Warning":
            st.warning("Consumption has passed the warning threshold.")
        elif bs["status"] == "At risk":
            st.warning("The projected month-end consumption exceeds the budget.")
        elif bs["status"] == "Normal":
            st.success("Consumption is within the budget.")
        else:
            st.info("No readings are recorded for this building.")
        if a["message"]:
            st.warning(a["message"])

        tab_hist, tab_fc, tab_an, tab_rec = st.tabs(["History", "Forecast", "Anomalies", "Recommendations"])

        with tab_hist:
            table = a["table"]
            if table.empty:
                st.info("No history to display.")
            else:
                days = st.radio("Period", [3, 7, 14, 30], index=1, horizontal=True,
                                format_func=lambda d: f"Last {d} days", key="bld_days")
                cutoff = table.index[-1] - pd.Timedelta(days=days)
                t = table[table.index > cutoff]
                fig = go.Figure()
                fig.add_scatter(x=t.index, y=t["actual_kwh"], mode="lines", name="Recorded consumption")
                fig.add_scatter(x=t.index, y=t["expected_kwh"], mode="lines", name="Model expected",
                                line=dict(dash="dot"))
                manual = df[(df["source"] == "manual") & (pd.DatetimeIndex(df["ts"]) > cutoff)]
                if not manual.empty:
                    fig.add_scatter(x=manual["ts"], y=manual["kwh"], mode="markers", name="Manual reading",
                                    marker=dict(symbol="diamond", size=9, color="black"))
                for key, label, color in (("critical_high", "Critical high", "firebrick"),
                                          ("warning_high", "Warning high", "darkorange"),
                                          ("unusual_low", "Unusual low", "royalblue")):
                    flagged = t[t["status"] == key]
                    if not flagged.empty:
                        fig.add_scatter(x=flagged.index, y=flagged["actual_kwh"], mode="markers", name=label,
                                        marker=dict(symbol="x", size=8, color=color))
                st.plotly_chart(style_fig(fig, "Recorded and expected consumption", "kWh per hour", 400),
                                key="bld_hist")
                st.caption("Recorded readings have source 'manual' (marked with diamonds) or 'simulated' (line only).")
            recent = df.tail(48).iloc[::-1]
            with st.expander("Most recent readings and their source"):
                st.dataframe(pd.DataFrame({"Timestamp": recent["ts"], "Energy (kWh)": recent["kwh"].round(2),
                                           "Source": recent["source"]}), hide_index=True)

        with tab_fc:
            if not a["ready"]:
                st.warning(a["message"] or "The forecast is not available.")
            else:
                f = a["forecast"]
                peak_time = f["expected_kwh"].idxmax()
                c = st.columns(3)
                c[0].metric("Expected, next 24 hours", f"{f['expected_kwh'].sum():,.0f} kWh")
                c[1].metric("Expected peak hour", f"{peak_time:%a %H:00}")
                c[2].metric("Expected peak load", f"{f['expected_kwh'].max():,.0f} kWh")
                past = a["table"].tail(48)
                fig = go.Figure()
                fig.add_scatter(x=past.index, y=past["actual_kwh"], mode="lines", name="Recorded consumption")
                fig.add_scatter(x=f.index, y=f["expected_kwh"], mode="lines+markers", name="Forecast")
                st.plotly_chart(style_fig(fig, "Next-24-hour forecast", "kWh per hour", 400), key="bld_fc")
                st.dataframe(pd.DataFrame({"Hour": f.index, "Expected (kWh)": f["expected_kwh"].round(1)}),
                             hide_index=True)

        with tab_an:
            c = st.columns(3)
            c[0].metric("Critical high (24 h)", it["anom"]["critical_high"])
            c[1].metric("Warning high (24 h)", it["anom"]["warning_high"])
            c[2].metric("Unusual low (24 h)", it["anom"]["unusual_low"])
            table = a["table"]
            if table.empty:
                st.info("No data.")
            else:
                recent = table[table.index > table.index[-1] - pd.Timedelta(days=7)]
                flagged = recent[recent["status"].isin(["critical_high", "warning_high", "unusual_low"])]
                src = df.set_index("ts")["source"]
                if flagged.empty:
                    st.write("No anomalous readings in the last 7 days.")
                else:
                    st.dataframe(pd.DataFrame({
                        "Timestamp": flagged.index,
                        "Recorded (kWh)": flagged["actual_kwh"].round(1).to_numpy(),
                        "Expected (kWh)": flagged["expected_kwh"].round(1).to_numpy(),
                        "Deviation (%)": flagged["deviation_pct"].round(1).to_numpy(),
                        "Classification": [an.STATUS_LABELS[s] for s in flagged["status"]],
                        "Source": [src.get(ts, "") for ts in flagged.index],
                    }).iloc[::-1], hide_index=True)
                th = BUNDLE["thresholds"]
                st.caption("Classification compares the normalised deviation (recorded minus expected, divided by the "
                           f"previous weekly average) with thresholds fixed on validation data: warning {th['warning_high']:.3f}, "
                           f"critical {th['critical_high']:.3f}, unusual low {th['unusual_low']:.3f}.")

        with tab_rec:
            for text_line in it["recs"]:
                st.markdown(f"- {text_line}")
            if it["suggested"] > 0:
                st.write(f"Suggested curtailment of non-essential loads: **{it['suggested']:.0f}%** "
                         f"(limit for {PRIORITY_LABEL[b['priority']].lower()}: {an.PRIORITY_CAP[b['priority']]:.0f}%).")

    st.divider()
    with st.expander("Register a new building"):
        if not is_admin():
            st.info("Administrator sign-in is required to register a building.")
        else:
            with st.form("add_building_form", clear_on_submit=True):
                name = st.text_input("Building name")
                priority = st.selectbox("Priority", PRIORITIES, index=1, format_func=lambda p: PRIORITY_LABEL[p])
                area = st.number_input("Floor area (m2)", min_value=100.0, value=5000.0, step=100.0)
                budget = st.number_input("Monthly budget (kWh)", min_value=1.0, value=40000.0, step=1000.0)
                threshold = st.number_input("Warning threshold (% of budget)", min_value=1.0, max_value=100.0,
                                            value=80.0, step=1.0)
                weekend = st.selectbox("Weekend days", ["4,5", "5,6"],
                                       format_func=lambda v: "Friday-Saturday" if v == "4,5" else "Saturday-Sunday")
                base = st.number_input("Simulator base load (kWh per hour), 0 = derive from floor area",
                                       min_value=0.0, value=0.0, step=1.0)
                peak = st.number_input("Simulator daytime load (kWh per hour), 0 = derive from floor area",
                                       min_value=0.0, value=0.0, step=1.0)
                submitted = st.form_submit_button("Register building")
            if submitted:
                existing = [n.lower() for n in db.list_buildings()["name"]]
                if not name.strip():
                    st.error("A building name is required.")
                elif name.strip().lower() in existing:
                    st.error("A building with this name already exists.")
                else:
                    d_base, d_peak = sim.default_profile(area)
                    new_id = db.add_building(name.strip(), priority, area, budget, threshold, weekend,
                                             base or d_base, peak or d_peak)
                    db.log_action(actor(), "building_added", f"{name.strip()} (id {new_id}), budget {budget:,.0f} kWh")
                    flash("success", f"Building '{name.strip()}' was registered. Seed its history on the Data Input page.")
                    st.rerun()


# --------------------------------------------------------------------------- page: data input
def page_data_input(items):
    st.header("Data Input and Monitoring")
    if not items:
        st.info("No buildings are registered.")
        return
    now = db.now_local()
    names = [i["b"]["name"] for i in items]
    choice = st.selectbox("Building", names, key="data_building")
    it = next(i for i in items if i["b"]["name"] == choice)
    b = it["b"]
    bid = int(b["id"])

    st.subheader("Manual data entry")
    st.caption("Enter the energy consumed during one hour. An existing reading for the same hour is replaced. "
               "Manual readings are stored with the source 'manual'.")
    with st.form(f"manual_form_{bid}"):
        c = st.columns(3)
        date_value = c[0].date_input("Date", value=now.date(), max_value=now.date())
        hour_value = c[1].selectbox("Hour (start of hour)", list(range(24)), index=max(now.hour - 1, 0),
                                    format_func=lambda h: f"{h:02d}:00")
        kwh_value = c[2].number_input("Energy consumed (kWh)", min_value=0.0, value=100.0, step=1.0)
        submitted = st.form_submit_button("Save reading")
    if submitted:
        ts = datetime.combine(date_value, time(int(hour_value)))
        if ts > pd.Timestamp(now).floor("h").to_pydatetime():
            st.error("The selected hour has not started yet.")
        else:
            frame = pd.DataFrame({"ts": [ts], "kwh": [kwh_value], "control_factor": [1.0]})
            db.insert_readings(bid, frame, "manual", overwrite=True)
            db.log_action(actor(), "manual_reading", f"{b['name']} {ts:%Y-%m-%d %H:00} = {kwh_value:.2f} kWh")
            flash("success", f"Manual reading saved for {b['name']} at {ts:%Y-%m-%d %H:00}.")
            st.rerun()

    st.subheader("Simulator")
    st.caption("Simulated readings are stored with the source 'simulated'. Active control commands reduce the "
               "consumption of newly generated simulated readings.")
    apply_all = st.checkbox("Apply to all buildings", value=False, key="sim_all")
    targets = [i["b"] for i in items] if apply_all else [b]

    left, right = st.columns(2)
    with left:
        st.markdown("**Seed hourly history**")
        days = st.slider("History length (days)", min_value=8, max_value=40, value=14, key="seed_days")
        st.caption("History ends at the last completed hour. Existing readings are not overwritten.")
        if st.button("Seed history"):
            end = pd.Timestamp(now).floor("h") - pd.Timedelta(hours=1)
            index = pd.date_range(end=end, periods=int(days) * 24, freq="h")
            lines = []
            for tb in targets:
                gen = sim.generate_readings(tb, index)
                n = db.insert_readings(int(tb["id"]), gen, "simulated", overwrite=False)
                db.log_action(actor(), "simulator_seed", f"{tb['name']}: {n} readings, {days} days")
                lines.append(f"{tb['name']}: {n} readings added")
            flash("success", "History seeded. " + "; ".join(lines))
            st.rerun()
    with right:
        st.markdown("**Generate live readings**")
        hours = st.number_input("Hours to generate", min_value=1, max_value=72, value=24, step=1, key="gen_hours")
        inject = st.checkbox("Inject a high-consumption fault in the last generated hours", key="gen_fault")
        multiplier, fault_hours = 1.0, 0
        if inject:
            multiplier = st.number_input("Fault multiplier", min_value=1.1, max_value=5.0, value=1.8, step=0.1)
            fault_hours = int(st.number_input("Fault duration (hours)", min_value=1, max_value=24, value=3, step=1))
        st.caption("Readings continue after the building's latest reading.")
        if st.button("Generate readings"):
            lines, problems = [], []
            for tb in targets:
                last = db.get_last_ts(int(tb["id"]))
                if last is None:
                    problems.append(f"{tb['name']}: no history, seed it first")
                    continue
                index = pd.date_range(start=last + pd.Timedelta(hours=1), periods=int(hours), freq="h")
                commands = db.get_active_commands(int(tb["id"]))
                gen = sim.generate_readings(tb, index, commands, multiplier, fault_hours)
                n = db.insert_readings(int(tb["id"]), gen, "simulated", overwrite=False)
                reduced = int((gen["control_factor"] < 0.9999).sum())
                db.log_action(actor(), "simulator_generate",
                              f"{tb['name']}: {n} readings, {reduced} reduced by control, fault x{multiplier:g} for {fault_hours} h")
                lines.append(f"{tb['name']}: {n} readings ({reduced} reduced by active control commands)")
            db.refresh_command_status()
            if problems:
                flash("warning", "; ".join(lines + problems))
            else:
                flash("success", "Readings generated. " + "; ".join(lines))
            st.rerun()

    st.subheader("Historical data")
    counts = db.reading_counts(bid).set_index("source")["n"] if not db.reading_counts(bid).empty else pd.Series(dtype=int)
    c = st.columns(3)
    c[0].metric("Manual readings", int(counts.get("manual", 0)))
    c[1].metric("Simulated readings", int(counts.get("simulated", 0)))
    last = db.get_last_ts(bid)
    c[2].metric("Latest reading", f"{last:%Y-%m-%d %H:00}" if last is not None else "none")
    f1, f2 = st.columns(2)
    source = f1.selectbox("Source filter", ["all", "manual", "simulated"], key="src_filter")
    limit = f2.selectbox("Rows", [48, 168, 336, 720], index=1, key="row_limit")
    table = db.get_readings_table(bid, source, int(limit))
    if table.empty:
        st.info("No readings match the selection.")
    else:
        view = pd.DataFrame({"Timestamp": table["ts"], "Energy (kWh)": table["kwh"].round(2),
                             "Source": table["source"],
                             "Control reduction (%)": ((1 - table["control_factor"]) * 100).round(1)})
        st.dataframe(view, hide_index=True)
        st.download_button("Download table as CSV", view.to_csv(index=False).encode("utf-8"),
                           file_name=f"readings_{bid}.csv", mime="text/csv")


# --------------------------------------------------------------------------- page: energy management
def page_management(items):
    st.header("Energy Management")
    if not items:
        st.info("No buildings are registered.")
        return
    if not is_admin():
        st.info("Viewer role: settings and commands are read-only. Sign in as administrator in the sidebar to modify them.")

    tab_budget, tab_viol, tab_ctrl, tab_log = st.tabs(
        ["Budgets and priorities", "Active violations", "Control commands", "Action log"])

    with tab_budget:
        st.dataframe(pd.DataFrame([{
            "Building": i["b"]["name"], "Priority": PRIORITY_LABEL[i["b"]["priority"]],
            "Monthly budget (kWh)": num(i["bs"]["budget"]), "Warning threshold (%)": num(i["bs"]["threshold"]),
            "Month to date (kWh)": num(i["bs"]["mtd"]), "Remaining (kWh)": num(i["bs"]["remaining"]),
            "Budget status": i["bs"]["status"]} for i in items]), hide_index=True)
        if is_admin():
            it = building_selector(items, "budget_building")
            b = it["b"]
            bid = int(b["id"])
            with st.form(f"budget_form_{bid}"):
                budget = st.number_input("Monthly budget (kWh)", min_value=1.0, value=float(b["monthly_budget_kwh"]), step=1000.0)
                threshold = st.number_input("Warning threshold (% of budget)", min_value=1.0, max_value=100.0,
                                            value=float(b["warning_threshold_pct"]), step=1.0)
                priority = st.selectbox("Priority", PRIORITIES, index=PRIORITIES.index(b["priority"]),
                                        format_func=lambda p: PRIORITY_LABEL[p])
                saved = st.form_submit_button("Save settings")
            if saved:
                db.update_building(bid, priority, budget, threshold)
                db.log_action(actor(), "settings_updated",
                              f"{b['name']}: budget {budget:,.0f} kWh, threshold {threshold:.0f}%, priority {priority}")
                flash("success", f"Settings saved for {b['name']}.")
                st.rerun()

    with tab_viol:
        alerts = an.collect_alerts(items)
        st.subheader("Alerts")
        if alerts.empty:
            st.write("No active alerts.")
        else:
            st.dataframe(alerts, hide_index=True)
        st.subheader("Recommendations by priority")
        order = {"High": 0, "Standard": 1, "Low": 2}
        for it in sorted(items, key=lambda i: (order[i["b"]["priority"]], -i["bs"]["usage_pct"])):
            label = f"{it['b']['name']} - {PRIORITY_LABEL[it['b']['priority']]} - {it['bs']['status']}"
            with st.expander(label, expanded=it["bs"]["status"] in ("Exceeded", "Warning", "At risk")):
                for line in it["recs"]:
                    st.markdown(f"- {line}")
                if it["suggested"] > 0:
                    st.write(f"Suggested curtailment: **{it['suggested']:.0f}%** of non-essential loads.")

    with tab_ctrl:
        st.caption("Commands are simulated. They are logged in the database and reduce the consumption of "
                   "subsequently generated simulated readings in the stated window. Manual readings are not affected.")
        if is_admin():
            it = building_selector(items, "ctl_building")
            b = it["b"]
            bid = int(b["id"])
            cap = an.PRIORITY_CAP[b["priority"]]
            default = float(min(max(round(it["suggested"]), 1), 50)) if it["suggested"] > 0 else 10.0
            st.caption(f"Priority limit for {PRIORITY_LABEL[b['priority']].lower()}: {cap:.0f}%. "
                       f"Recommended reduction: {it['suggested']:.0f}%.")
            with st.form(f"ctl_form_{bid}"):
                ctype = st.selectbox("Command", sim.COMMAND_TYPES)
                pct = st.number_input("Load reduction (%)", min_value=1.0, max_value=50.0, value=default, step=1.0)
                hours = st.number_input("Duration (hours)", min_value=1, max_value=168, value=24, step=1)
                note = st.text_input("Note (optional)")
                override = st.checkbox("Override the priority limit")
                execute = st.form_submit_button("Execute command")
            if execute:
                if pct > cap and not override:
                    st.error(f"The requested reduction exceeds the {cap:.0f}% limit for "
                             f"{PRIORITY_LABEL[b['priority']].lower()}. Lower it or select the override.")
                else:
                    last = db.get_last_ts(bid)
                    start = last + pd.Timedelta(hours=1) if last is not None else pd.Timestamp(db.now_local()).floor("h")
                    cid = db.add_command(bid, ctype, pct, int(hours), start.to_pydatetime(), actor(), note.strip())
                    db.log_action(actor(), "control_command", f"#{cid} {ctype} in {b['name']} by {pct:g}% for {int(hours)} h")
                    flash("success", f"Command #{cid} issued: {ctype} in {b['name']} by {pct:g}% for {int(hours)} h, "
                                     f"effective from {start:%Y-%m-%d %H:00}. Status: active.")
                    st.rerun()

        st.subheader("Active commands")
        active = db.list_commands(100, only_active=True)
        if active.empty:
            st.write("No active commands.")
        else:
            st.dataframe(format_commands(active), hide_index=True)
            if is_admin():
                for row in active.itertuples():
                    if st.button(f"Cancel command #{row.id} ({row.building})", key=f"cancel_{row.id}"):
                        db.cancel_command(int(row.id))
                        db.log_action(actor(), "control_cancelled", f"#{row.id} in {row.building}")
                        flash("success", f"Command #{row.id} was cancelled.")
                        st.rerun()
        saved_total = sum(i["saved_kwh"] for i in items)
        st.metric("Energy avoided by control commands (simulated readings)", f"{saved_total:,.0f} kWh")

    with tab_log:
        st.subheader("Control command log")
        commands = db.list_commands(200)
        if commands.empty:
            st.write("No control commands have been issued.")
        else:
            st.dataframe(format_commands(commands), hide_index=True)
        st.subheader("Audit log")
        audit = db.list_audit(200)
        if audit.empty:
            st.write("No entries.")
        else:
            st.dataframe(audit.rename(columns={"ts": "Time", "actor": "Actor", "action": "Action", "detail": "Detail"}),
                         hide_index=True)


# --------------------------------------------------------------------------- page: reports
def page_reports(items):
    st.header("Reports and Analytics")
    if not items:
        st.info("No buildings are registered.")
        return
    tab_cmp, tab_trend, tab_ml = st.tabs(["Building comparison", "Historical trends", "ML forecast and anomaly summary"])

    with tab_cmp:
        rows = []
        for it in items:
            b, bs, pos, df = it["b"], it["bs"], it["pos"], it["df"]
            rows.append({
                "Building": b["name"], "Priority": PRIORITY_LABEL[b["priority"]], "Area (m2)": num(b["area_m2"]),
                "Month to date (kWh)": num(bs["mtd"]), "Budget (kWh)": num(bs["budget"]),
                "Budget used (%)": num(bs["usage_pct"], 1), "Projected month end (%)": num(bs["projected_pct"], 1),
                "Recent daily use (kWh)": num(bs["daily_rate"]), "Intensity (kWh/m2/day)": num(pos["intensity"], 3),
                "Peer position": pos["band"], "Peak hourly load (kWh)": num(df["kwh"].max()) if not df.empty else None,
                "Energy avoided by control (kWh)": num(it["saved_kwh"]), "Budget status": bs["status"],
            })
        comparison = pd.DataFrame(rows)
        st.dataframe(comparison, hide_index=True)
        st.download_button("Download comparison as CSV", comparison.to_csv(index=False).encode("utf-8"),
                           file_name="building_comparison.csv", mime="text/csv")
        c1, c2 = st.columns(2)
        fig = go.Figure(go.Bar(x=comparison["Building"], y=comparison["Budget used (%)"], name="Budget used"))
        fig.add_hline(y=100, line_dash="dash")
        c1.plotly_chart(style_fig(fig, "Budget used (%)", "Percent of monthly budget"), key="rep_usage")
        fig = go.Figure(go.Bar(x=comparison["Building"], y=comparison["Intensity (kWh/m2/day)"], name="Intensity"))
        for label, key in (("Peer 25th percentile", "p25"), ("Peer 75th percentile", "p75")):
            value = items[0]["pos"][key]
            if finite(value):
                fig.add_hline(y=value, line_dash="dot", annotation_text=label)
        c2.plotly_chart(style_fig(fig, "Energy intensity (kWh/m2/day)", "kWh per m2 per day"), key="rep_intensity")

    with tab_trend:
        fig = go.Figure()
        for it in items:
            if it["df"].empty:
                continue
            daily = it["df"].set_index(pd.DatetimeIndex(it["df"]["ts"]))["kwh"].resample("D").agg(["sum", "count"])
            daily = daily[daily["count"] == 24]
            fig.add_scatter(x=daily.index, y=daily["sum"], mode="lines+markers", name=it["b"]["name"])
        st.plotly_chart(style_fig(fig, "Daily consumption (complete days)", "kWh per day"), key="rep_daily")

        fig = go.Figure()
        for it in items:
            df = it["df"]
            if df.empty:
                continue
            idx = pd.DatetimeIndex(df["ts"])
            work = ~np.isin(idx.dayofweek.to_numpy(), sim.parse_weekend(it["b"]["weekend_days"]))
            profile = df.loc[work].groupby(idx[work].hour)["kwh"].mean()
            fig.add_scatter(x=profile.index, y=profile.values, mode="lines", name=it["b"]["name"])
        fig.update_xaxes(title="Hour of day")
        st.plotly_chart(style_fig(fig, "Average working-day load profile", "kWh per hour"), key="rep_profile")

        fig = go.Figure()
        source_rows = []
        for it in items:
            if not it["df"].empty:
                for src, total in it["df"].groupby("source")["kwh"].sum().items():
                    source_rows.append((it["b"]["name"], src, total))
        if source_rows:
            sdf = pd.DataFrame(source_rows, columns=["Building", "Source", "kWh"])
            for src in ("manual", "simulated"):
                part = sdf[sdf["Source"] == src]
                fig.add_bar(x=part["Building"], y=part["kWh"], name=src.capitalize())
            fig.update_layout(barmode="stack")
            st.plotly_chart(style_fig(fig, "Recorded energy by data source", "kWh"), key="rep_source")

    with tab_ml:
        th = BUNDLE["thresholds"]
        c = st.columns(4)
        c[0].metric("Model", BUNDLE.get("model_name", "n/a"))
        c[1].metric("Warning threshold", f"{th['warning_high']:.3f}")
        c[2].metric("Critical threshold", f"{th['critical_high']:.3f}")
        c[3].metric("Unusual-low threshold", f"{th['unusual_low']:.3f}")
        st.caption("The model was trained offline on a public benchmark dataset. Operational input in this system "
                   "comes only from manual and simulated readings. Thresholds are normalised deviations from the "
                   "forecast, fixed on validation data. Agreement metrics below compare the model with readings "
                   "recorded here; they are not training-set accuracy.")
        rows = []
        for it in items:
            a, t = it["an"], it["an"]["table"]
            valid = t.dropna(subset=["actual_kwh", "expected_kwh"]) if not t.empty else t
            mae = wape = float("nan")
            last7 = {"critical_high": 0, "warning_high": 0, "unusual_low": 0}
            rate = float("nan")
            if not valid.empty:
                err = (valid["actual_kwh"] - valid["expected_kwh"]).abs()
                mae = float(err.mean())
                wape = float(err.sum() / valid["actual_kwh"].sum() * 100.0)
                recent = valid[valid.index > valid.index[-1] - pd.Timedelta(days=7)]
                for k in last7:
                    last7[k] = int((recent["status"] == k).sum())
                rate = sum(last7.values()) / max(len(recent), 1) * 100.0
            f = a["forecast"]
            peak = f["expected_kwh"].idxmax() if a["ready"] else None
            rows.append({
                "Building": it["b"]["name"], "Hourly readings": a["hours"],
                "Forecast available": "Yes" if a["ready"] else "No",
                "Expected next 24 h (kWh)": num(f["expected_kwh"].sum()) if a["ready"] else None,
                "Forecast peak": f"{peak:%a %H:00}" if peak is not None else None,
                "Critical high (7 d)": last7["critical_high"], "Warning high (7 d)": last7["warning_high"],
                "Unusual low (7 d)": last7["unusual_low"], "Flag rate (%)": num(rate, 1),
                "MAE (kWh)": num(mae, 1), "WAPE (%)": num(wape, 1),
            })
        summary = pd.DataFrame(rows)
        st.dataframe(summary, hide_index=True)
        st.download_button("Download ML summary as CSV", summary.to_csv(index=False).encode("utf-8"),
                           file_name="ml_summary.csv", mime="text/csv")
        fig = go.Figure()
        for col in ("Critical high (7 d)", "Warning high (7 d)", "Unusual low (7 d)"):
            fig.add_bar(x=summary["Building"], y=summary[col], name=col.replace(" (7 d)", ""))
        fig.update_layout(barmode="group")
        st.plotly_chart(style_fig(fig, "Flagged readings in the last 7 days", "Number of readings"), key="rep_flags")

        ready = [i for i in items if i["an"]["ready"]]
        if ready:
            fig = go.Figure()
            for it in ready:
                f = it["an"]["forecast"]
                fig.add_scatter(x=f.index, y=f["expected_kwh"], mode="lines", name=it["b"]["name"])
            st.plotly_chart(style_fig(fig, "Next-24-hour forecast", "kWh per hour"), key="rep_forecast")


# --------------------------------------------------------------------------- router
show_flash()
portfolio = compute_portfolio()
if page == "Main Dashboard":
    page_dashboard(portfolio)
elif page == "Buildings":
    page_buildings(portfolio)
elif page == "Data Input and Monitoring":
    page_data_input(portfolio)
elif page == "Energy Management":
    page_management(portfolio)
else:
    page_reports(portfolio)
