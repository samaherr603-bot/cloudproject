"""Database access layer (PostgreSQL on Neon, accessed through SQLAlchemy + psycopg2)."""
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st
from sqlalchemy import create_engine, text

TZ = ZoneInfo("Asia/Baghdad")
SCHEMA_FILE = Path(__file__).parent / "schema.sql"


def now_local() -> datetime:
    """Current local time as a naive datetime (all timestamps are stored in local time)."""
    return datetime.now(TZ).replace(tzinfo=None, microsecond=0)


# --------------------------------------------------------------------------- connection
@st.cache_resource(show_spinner=False)
def get_engine():
    url = st.secrets["database"]["url"].strip()
    for prefix in ("postgresql://", "postgres://"):
        if url.startswith(prefix):
            url = "postgresql+psycopg2://" + url[len(prefix):]
            break
    return create_engine(url, pool_size=3, max_overflow=2, pool_pre_ping=True, pool_recycle=240)


@st.cache_resource(show_spinner=False)
def init_db() -> bool:
    """Create the tables (if missing) and seed the two default buildings."""
    with get_engine().begin() as conn:
        conn.exec_driver_sql(SCHEMA_FILE.read_text(encoding="utf-8"))
    return True


def _df(sql: str, **params) -> pd.DataFrame:
    with get_engine().connect() as conn:
        return pd.read_sql(text(sql), conn, params=params)


def _exec(sql: str, **params):
    with get_engine().begin() as conn:
        result = conn.execute(text(sql), params)
        row = result.fetchone() if result.returns_rows else None
    st.cache_data.clear()
    return row


# --------------------------------------------------------------------------- reads
@st.cache_data(ttl=30, show_spinner=False)
def list_buildings() -> pd.DataFrame:
    return _df(
        "SELECT * FROM buildings "
        "ORDER BY CASE priority WHEN 'High' THEN 0 WHEN 'Standard' THEN 1 ELSE 2 END, name"
    )


@st.cache_data(ttl=30, show_spinner=False)
def get_readings(building_id: int, month_start: datetime) -> pd.DataFrame:
    """Readings of the last 45 days (or since the start of the current month if earlier)."""
    return _df(
        """
        SELECT ts, kwh, source, control_factor
        FROM readings
        WHERE building_id = :b
          AND ts >= LEAST(
                COALESCE((SELECT MAX(ts) FROM readings WHERE building_id = :b), :ms)
                - INTERVAL '45 days', :ms)
        ORDER BY ts
        """,
        b=int(building_id), ms=month_start,
    )


@st.cache_data(ttl=30, show_spinner=False)
def get_readings_table(building_id: int, source: str, limit: int) -> pd.DataFrame:
    clause = "" if source == "all" else "AND source = :src"
    params = {"b": int(building_id), "lim": int(limit)}
    if source != "all":
        params["src"] = source
    return _df(
        f"SELECT ts, kwh, source, control_factor FROM readings "
        f"WHERE building_id = :b {clause} ORDER BY ts DESC LIMIT :lim",
        **params,
    )


@st.cache_data(ttl=30, show_spinner=False)
def reading_counts(building_id: int) -> pd.DataFrame:
    return _df(
        "SELECT source, COUNT(*) AS n FROM readings WHERE building_id = :b GROUP BY source",
        b=int(building_id),
    )


@st.cache_data(ttl=30, show_spinner=False)
def get_last_ts(building_id: int):
    df = _df("SELECT MAX(ts) AS last_ts FROM readings WHERE building_id = :b", b=int(building_id))
    value = df["last_ts"].iloc[0]
    return None if pd.isna(value) else pd.Timestamp(value)


@st.cache_data(ttl=30, show_spinner=False)
def list_commands(limit: int = 100, only_active: bool = False) -> pd.DataFrame:
    where = "WHERE c.status = 'active'" if only_active else ""
    return _df(
        f"""
        SELECT c.id, b.name AS building, c.building_id, c.command_type, c.reduction_pct,
               c.duration_hours, c.applies_from, c.applies_until, c.status,
               c.issued_by, c.note, c.created_at
        FROM control_commands c JOIN buildings b ON b.id = c.building_id
        {where}
        ORDER BY c.id DESC LIMIT :lim
        """,
        lim=int(limit),
    )


@st.cache_data(ttl=30, show_spinner=False)
def get_active_commands(building_id: int) -> list:
    df = _df(
        "SELECT reduction_pct, applies_from, applies_until FROM control_commands "
        "WHERE building_id = :b AND status = 'active'",
        b=int(building_id),
    )
    return df.to_dict("records")


@st.cache_data(ttl=30, show_spinner=False)
def list_audit(limit: int = 100) -> pd.DataFrame:
    return _df("SELECT ts, actor, action, detail FROM audit_log ORDER BY id DESC LIMIT :lim",
               lim=int(limit))


# --------------------------------------------------------------------------- writes
def insert_readings(building_id: int, readings: pd.DataFrame, source: str, overwrite: bool) -> int:
    """Insert readings in one round trip. `readings` has columns ts, kwh, control_factor.
    overwrite=True replaces an existing reading of the same hour (manual entry);
    overwrite=False keeps existing readings (simulator)."""
    if readings.empty:
        return 0
    if source not in ("manual", "simulated"):
        raise ValueError("source must be 'manual' or 'simulated'")
    on_conflict = (
        "DO UPDATE SET kwh = EXCLUDED.kwh, source = EXCLUDED.source, "
        "control_factor = EXCLUDED.control_factor, created_at = EXCLUDED.created_at"
        if overwrite else "DO NOTHING"
    )
    sql = f"""
        INSERT INTO readings (building_id, ts, kwh, source, control_factor, created_at)
        SELECT :b, t.ts, t.kwh, :src, t.cf, :now
        FROM unnest(CAST(:ts AS timestamp[]),
                    CAST(:kwh AS double precision[]),
                    CAST(:cf AS double precision[])) AS t(ts, kwh, cf)
        ON CONFLICT (building_id, ts) {on_conflict}
    """
    params = {
        "b": int(building_id),
        "src": source,
        "now": now_local(),
        "ts": [pd.Timestamp(t).to_pydatetime() for t in readings["ts"]],
        "kwh": [float(v) for v in readings["kwh"]],
        "cf": [float(v) for v in readings["control_factor"]],
    }
    with get_engine().begin() as conn:
        result = conn.execute(text(sql), params)
    st.cache_data.clear()
    return int(result.rowcount)


def add_building(name, priority, area_m2, budget_kwh, threshold_pct, weekend_days,
                 sim_base_kwh, sim_peak_kwh) -> int:
    row = _exec(
        """
        INSERT INTO buildings (name, priority, area_m2, monthly_budget_kwh, warning_threshold_pct,
                               weekend_days, sim_base_kwh, sim_peak_kwh)
        VALUES (:name, :priority, :area, :budget, :thr, :wk, :base, :peak)
        RETURNING id
        """,
        name=name, priority=priority, area=float(area_m2), budget=float(budget_kwh),
        thr=float(threshold_pct), wk=weekend_days, base=float(sim_base_kwh), peak=float(sim_peak_kwh),
    )
    return int(row[0])


def update_building(building_id: int, priority: str, budget_kwh: float, threshold_pct: float):
    _exec(
        "UPDATE buildings SET priority = :p, monthly_budget_kwh = :b, warning_threshold_pct = :t "
        "WHERE id = :id",
        p=priority, b=float(budget_kwh), t=float(threshold_pct), id=int(building_id),
    )


def add_command(building_id: int, command_type: str, reduction_pct: float, duration_hours: int,
                applies_from: datetime, issued_by: str, note: str) -> int:
    applies_until = pd.Timestamp(applies_from) + timedelta(hours=int(duration_hours))
    row = _exec(
        """
        INSERT INTO control_commands (building_id, command_type, reduction_pct, duration_hours,
                                      applies_from, applies_until, status, issued_by, note, created_at)
        VALUES (:b, :type, :pct, :hours, :f, :u, 'active', :by, :note, :now)
        RETURNING id
        """,
        b=int(building_id), type=command_type, pct=float(reduction_pct), hours=int(duration_hours),
        f=pd.Timestamp(applies_from).to_pydatetime(), u=applies_until.to_pydatetime(),
        by=issued_by, note=note, now=now_local(),
    )
    return int(row[0])


def cancel_command(command_id: int):
    _exec("UPDATE control_commands SET status = 'cancelled' WHERE id = :id AND status = 'active'",
          id=int(command_id))


def refresh_command_status():
    """A command is completed once the building's readings reach the end of its window."""
    with get_engine().begin() as conn:
        result = conn.execute(text(
            """
            UPDATE control_commands c SET status = 'completed'
            WHERE c.status = 'active'
              AND c.applies_until <= COALESCE(
                    (SELECT MAX(r.ts) + INTERVAL '1 hour' FROM readings r WHERE r.building_id = c.building_id),
                    CAST('-infinity' AS timestamp))
            """
        ))
    if result.rowcount:
        st.cache_data.clear()


def log_action(actor: str, action: str, detail: str = ""):
    _exec("INSERT INTO audit_log (ts, actor, action, detail) VALUES (:ts, :a, :act, :d)",
          ts=now_local(), a=actor, act=action, d=detail)
