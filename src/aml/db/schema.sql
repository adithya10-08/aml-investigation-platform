-- Core schema. Run automatically by docker-compose on first start,
-- or manually with:  python -m aml.db.init

-- Raw transactions from the IBM AML dataset (dataset RECORDS: ground truth source).
CREATE TABLE IF NOT EXISTS transactions (
    txn_id            BIGINT PRIMARY KEY,
    ts                TIMESTAMP      NOT NULL,
    from_account      TEXT           NOT NULL,   -- "<bank>_<account>" (account ids are only unique per bank)
    to_account        TEXT           NOT NULL,
    amount_received   NUMERIC(20, 2) NOT NULL,
    receiving_currency TEXT          NOT NULL,
    amount_paid       NUMERIC(20, 2) NOT NULL,
    payment_currency  TEXT           NOT NULL,
    payment_format    TEXT           NOT NULL,
    is_laundering     BOOLEAN        NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_txn_from ON transactions (from_account);
CREATE INDEX IF NOT EXISTS idx_txn_to   ON transactions (to_account);
CREATE INDEX IF NOT EXISTS idx_txn_ts   ON transactions (ts);

-- Laundering typologies from <dataset>_Patterns.txt (ground-truth pattern groups).
CREATE TABLE IF NOT EXISTS laundering_patterns (
    pattern_id   INTEGER PRIMARY KEY,
    pattern_type TEXT NOT NULL,          -- FAN-OUT, FAN-IN, CYCLE, ...
    description  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS pattern_transactions (
    pattern_id   INTEGER REFERENCES laundering_patterns(pattern_id),
    ts           TIMESTAMP NOT NULL,
    from_account TEXT NOT NULL,
    to_account   TEXT NOT NULL,
    amount_paid  NUMERIC(20, 2) NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_pt_from ON pattern_transactions (from_account);
CREATE INDEX IF NOT EXISTS idx_pt_to   ON pattern_transactions (to_account);

-- USD value of one unit of each currency, derived from the data (python -m aml.data.fx).
CREATE TABLE IF NOT EXISTS fx_rates (
    currency     TEXT PRIMARY KEY,
    usd_per_unit DOUBLE PRECISION
);

-- Model outputs (PREDICTIONS: never treated as proof).
CREATE TABLE IF NOT EXISTS alerts (
    alert_id      BIGSERIAL PRIMARY KEY,
    txn_id        BIGINT REFERENCES transactions(txn_id),
    model_version TEXT NOT NULL,
    risk_score    DOUBLE PRECISION NOT NULL CHECK (risk_score BETWEEN 0 AND 1),
    reasons       JSONB,                 -- top SHAP contributions
    created_at    TIMESTAMP NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_alerts_score ON alerts (risk_score DESC);

-- Risk score for every transaction after the training period (PREDICTIONS).
CREATE TABLE IF NOT EXISTS txn_scores (
    txn_id     BIGINT PRIMARY KEY,
    risk_score DOUBLE PRECISION NOT NULL
);

-- Investigation case management.
CREATE TABLE IF NOT EXISTS cases (
    case_id     BIGSERIAL PRIMARY KEY,
    title       TEXT NOT NULL,
    account_id  TEXT,
    status      TEXT NOT NULL DEFAULT 'open'
                CHECK (status IN ('open', 'under_review', 'escalated', 'closed_no_action', 'closed_reported')),
    notes       TEXT,
    created_at  TIMESTAMP NOT NULL DEFAULT now(),
    updated_at  TIMESTAMP NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS case_alerts (
    case_id  BIGINT REFERENCES cases(case_id) ON DELETE CASCADE,
    alert_id BIGINT REFERENCES alerts(alert_id) ON DELETE CASCADE,
    PRIMARY KEY (case_id, alert_id)
);
