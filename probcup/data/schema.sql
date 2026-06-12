-- Probability Cup SQLite schema. See PRD.MD §10.1.
-- All timestamps are ISO-8601 UTC strings (SQLite has no native datetime).

PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS matches (
    match_id TEXT PRIMARY KEY,
    stage TEXT NOT NULL CHECK (stage IN ('group', 'r32', 'r16', 'qf', 'sf', 'final')),
    stage_multiplier REAL NOT NULL,
    home_team TEXT NOT NULL,
    away_team TEXT NOT NULL,
    kickoff_utc TEXT NOT NULL,
    venue TEXT,
    is_neutral INTEGER NOT NULL DEFAULT 1 CHECK (is_neutral IN (0, 1)),
    status TEXT NOT NULL DEFAULT 'scheduled'
        CHECK (status IN ('scheduled', 'live', 'finished', 'abandoned')),
    platform_match_id TEXT UNIQUE,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_matches_kickoff ON matches(kickoff_utc);
CREATE INDEX IF NOT EXISTS idx_matches_stage ON matches(stage);

CREATE TABLE IF NOT EXISTS questions (
    question_id TEXT PRIMARY KEY,
    match_id TEXT NOT NULL REFERENCES matches(match_id),
    question_family TEXT NOT NULL CHECK (question_family IN (
        '1x2', 'totals', 'btts',
        'corners_ht', 'corners_ht_comparative',
        'offsides_2plus',
        'cards_half', 'cards_match',
        'player_prop',
        'first_event',
        'knockout',
        'compound',
        'penalty',
        'ht_state', 'half_team',
        'sot_comparative',
        'unclassified',
        'other'
    )),
    question_text TEXT NOT NULL,
    payload TEXT,   -- JSON: thresholds, player names, etc.
    opens_at TEXT,
    closes_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open'
        CHECK (status IN ('open', 'closed', 'settled', 'cancelled', 'skipped')),
    platform_market_id TEXT UNIQUE,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_questions_match ON questions(match_id);
CREATE INDEX IF NOT EXISTS idx_questions_family ON questions(question_family);
CREATE INDEX IF NOT EXISTS idx_questions_closes ON questions(closes_at);

CREATE TABLE IF NOT EXISTS model_versions (
    model_version_id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name TEXT NOT NULL,
    version_tag TEXT NOT NULL,
    params TEXT,         -- JSON
    backtest_brier REAL, -- on backtest dataset, per family
    notes TEXT,
    trained_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE (model_name, version_tag)
);

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    question_id TEXT NOT NULL REFERENCES questions(question_id),
    model_version_id INTEGER NOT NULL REFERENCES model_versions(model_version_id),
    raw_p REAL NOT NULL CHECK (raw_p BETWEEN 0.0 AND 1.0),
    features TEXT,       -- JSON, what fed the model
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_predictions_question ON predictions(question_id);

CREATE TABLE IF NOT EXISTS submissions (
    submission_id INTEGER PRIMARY KEY AUTOINCREMENT,
    question_id TEXT NOT NULL REFERENCES questions(question_id),
    phase INTEGER NOT NULL CHECK (phase IN (1, 2, 3)),
    submitted_p REAL NOT NULL CHECK (submitted_p BETWEEN 0.0 AND 1.0),
    model_p REAL,
    market_p REAL,
    blend_weight REAL,        -- model weight, market weight = 1 - blend_weight
    shrinkage_factor REAL,
    override_reason TEXT,     -- free text if human edited model output
    was_human_approved INTEGER NOT NULL DEFAULT 0 CHECK (was_human_approved IN (0, 1)),
    platform_ack TEXT,        -- JSON response from SportsPredict API
    platform_prediction_id TEXT,  -- so we can PATCH to update later
    submission_kind TEXT NOT NULL DEFAULT 'manual'
        CHECK (submission_kind IN ('manual', 'api_create', 'api_update', 'dry_run')),
    submitted_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_submissions_question_time
    ON submissions(question_id, submitted_at DESC);

-- View: the latest (final) submission per question — this is what's scored.
CREATE VIEW IF NOT EXISTS final_submissions AS
SELECT s.*
FROM submissions s
JOIN (
    SELECT question_id, MAX(submitted_at) AS last_t
    FROM submissions
    GROUP BY question_id
) latest
  ON latest.question_id = s.question_id
 AND latest.last_t = s.submitted_at;

CREATE TABLE IF NOT EXISTS outcomes (
    outcome_id INTEGER PRIMARY KEY AUTOINCREMENT,
    question_id TEXT NOT NULL UNIQUE REFERENCES questions(question_id),
    outcome INTEGER NOT NULL CHECK (outcome IN (0, 1)),
    brier_score REAL,                  -- (final submitted_p - outcome)^2
    field_brier_estimate REAL,         -- our estimate; or actual if platform exposes it
    points_estimate REAL,              -- (field_brier - brier) * 100 * stage_multiplier
    settled_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_outcomes_question ON outcomes(question_id);
