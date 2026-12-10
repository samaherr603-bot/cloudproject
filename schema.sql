-- Schema for the Cloud-Based Electricity Management System (PostgreSQL).
-- Safe to run repeatedly: every statement is idempotent.
-- The application executes this file automatically at start-up.

CREATE TABLE IF NOT EXISTS buildings (
    id                    SERIAL PRIMARY KEY,
    name                  TEXT NOT NULL UNIQUE,
    priority              TEXT NOT NULL DEFAULT 'Standard'
                          CHECK (priority IN ('High', 'Standard', 'Low')),
    area_m2               DOUBLE PRECISION NOT NULL CHECK (area_m2 > 0),
    monthly_budget_kwh    DOUBLE PRECISION NOT NULL CHECK (monthly_budget_kwh > 0),
    warning_threshold_pct DOUBLE PRECISION NOT NULL DEFAULT 80
                          CHECK (warning_threshold_pct BETWEEN 1 AND 100),
    weekend_days          TEXT NOT NULL DEFAULT '4,5',      -- Monday = 0; '4,5' = Friday-Saturday
    sim_base_kwh          DOUBLE PRECISION NOT NULL,        -- simulator: night-time base load (kWh/h)
    sim_peak_kwh          DOUBLE PRECISION NOT NULL,        -- simulator: additional daytime load (kWh/h)
    created_at            TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS readings (
    id             BIGSERIAL PRIMARY KEY,
    building_id    INTEGER NOT NULL REFERENCES buildings (id) ON DELETE CASCADE,
    ts             TIMESTAMP NOT NULL,                      -- start of the hour, local time (Asia/Baghdad)
    kwh            DOUBLE PRECISION NOT NULL CHECK (kwh >= 0),
    source         TEXT NOT NULL CHECK (source IN ('manual', 'simulated')),
    control_factor DOUBLE PRECISION NOT NULL DEFAULT 1.0,   -- < 1.0 when a control command reduced the load
    created_at     TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (building_id, ts)
);

CREATE INDEX IF NOT EXISTS idx_readings_building_ts ON readings (building_id, ts DESC);

CREATE TABLE IF NOT EXISTS control_commands (
    id             SERIAL PRIMARY KEY,
    building_id    INTEGER NOT NULL REFERENCES buildings (id) ON DELETE CASCADE,
    command_type   TEXT NOT NULL,
    reduction_pct  DOUBLE PRECISION NOT NULL CHECK (reduction_pct > 0 AND reduction_pct <= 50),
    duration_hours INTEGER NOT NULL CHECK (duration_hours BETWEEN 1 AND 168),
    applies_from   TIMESTAMP NOT NULL,
    applies_until  TIMESTAMP NOT NULL,
    status         TEXT NOT NULL DEFAULT 'active'
                   CHECK (status IN ('active', 'completed', 'cancelled')),
    issued_by      TEXT NOT NULL DEFAULT 'administrator',
    note           TEXT,
    created_at     TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS audit_log (
    id     BIGSERIAL PRIMARY KEY,
    ts     TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    actor  TEXT NOT NULL,
    action TEXT NOT NULL,
    detail TEXT
);

-- Pre-seeded buildings
INSERT INTO buildings
    (name, priority, area_m2, monthly_budget_kwh, warning_threshold_pct, weekend_days, sim_base_kwh, sim_peak_kwh)
VALUES
    ('College of Engineering', 'High',     12000, 95000, 80, '4,5', 72, 144),
    ('College of Science',     'Standard',  8000, 62000, 80, '4,5', 48,  96)
ON CONFLICT (name) DO NOTHING;
