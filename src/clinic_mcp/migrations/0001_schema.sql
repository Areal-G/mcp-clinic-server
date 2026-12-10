-- Harbor Family Clinic: schema. Times are timestamptz (UTC on the wire); opening hours are local wall-clock times in
-- America/New_York and are turned into instants in Python, so daylight-saving changes are handled in one place.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS btree_gist;

-- API keys: hfc_<id>_<secret>. Only the SHA-256 of the secret is stored; the secret is shown once, at creation.
CREATE TABLE api_keys (
  id            text PRIMARY KEY CHECK (id ~ '^[a-z0-9]{10}$'),
  name          text NOT NULL CHECK (length(name) BETWEEN 1 AND 100),
  secret_sha256 bytea NOT NULL CHECK (octet_length(secret_sha256) = 32),
  scopes        text[] NOT NULL CHECK (cardinality(scopes) > 0),
  created_at    timestamptz NOT NULL DEFAULT now(),
  expires_at    timestamptz,
  revoked_at    timestamptz
);

CREATE TABLE providers (
  id            int GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  full_name     text NOT NULL,
  credentials   text NOT NULL CHECK (credentials IN ('MD', 'DO', 'NP', 'PA')),
  specialty     text NOT NULL,
  accepting_new boolean NOT NULL DEFAULT true,
  bio           text NOT NULL DEFAULT ''
);

CREATE TABLE visit_types (
  code              text PRIMARY KEY CHECK (code ~ '^[a-z_]+$'),
  name              text NOT NULL,
  minutes           int NOT NULL CHECK (minutes IN (15, 30, 45, 60)),
  new_patients_only boolean NOT NULL DEFAULT false,
  telehealth        boolean NOT NULL DEFAULT false,
  description       text NOT NULL DEFAULT ''
);

CREATE TABLE provider_visit_types (
  provider_id int NOT NULL REFERENCES providers (id),
  visit_type  text NOT NULL REFERENCES visit_types (code),
  PRIMARY KEY (provider_id, visit_type)
);

-- Weekly hours, local time. ISO weekday: 1 = Monday ... 7 = Sunday. One provider's blocks on a day never overlap.
CREATE TABLE provider_hours (
  provider_id int NOT NULL REFERENCES providers (id),
  weekday     smallint NOT NULL CHECK (weekday BETWEEN 1 AND 7),
  starts      time NOT NULL,
  ends        time NOT NULL,
  CHECK (starts < ends),
  CHECK (extract(minute FROM starts)::int % 15 = 0 AND extract(minute FROM ends)::int % 15 = 0),
  EXCLUDE USING gist (provider_id WITH =, weekday WITH =, tsrange('2000-01-01'::date + starts, '2000-01-01'::date + ends) WITH &&)
);

-- Days a provider is away (holiday, conference). Whole local days.
CREATE TABLE provider_time_off (
  provider_id int NOT NULL REFERENCES providers (id),
  day         date NOT NULL,
  reason      text NOT NULL DEFAULT '',
  PRIMARY KEY (provider_id, day)
);

CREATE TABLE patients (
  id            int GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  full_name     text NOT NULL,
  -- full_name folded for matching: lower case, accents and punctuation removed, single spaces (identity.name_key).
  name_key      text NOT NULL,
  date_of_birth date NOT NULL CHECK (date_of_birth > '1900-01-01'),
  phone         text NOT NULL CHECK (phone ~ '^[0-9]{10}$'),
  created_at    timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX patients_identity ON patients (name_key, date_of_birth);

CREATE TYPE appointment_status AS ENUM ('held', 'booked', 'cancelled', 'expired');

CREATE TABLE appointments (
  id               uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  provider_id      int NOT NULL REFERENCES providers (id),
  patient_id       int NOT NULL REFERENCES patients (id),
  visit_type       text NOT NULL REFERENCES visit_types (code),
  during           tstzrange NOT NULL CHECK (NOT isempty(during) AND lower_inc(during) AND NOT upper_inc(during)),
  status           appointment_status NOT NULL,
  reason           text NOT NULL DEFAULT '' CHECK (length(reason) <= 500),
  hold_expires_at  timestamptz,
  booked_via       text CHECK (booked_via IN ('confirmed_in_dialog', 'hold_confirmed', 'staff')),
  created_by_key   text NOT NULL REFERENCES api_keys (id),
  created_at       timestamptz NOT NULL DEFAULT now(),
  updated_at       timestamptz NOT NULL DEFAULT now(),
  cancelled_at     timestamptz,
  cancelled_by_key text REFERENCES api_keys (id),
  cancel_reason    text CHECK (length(cancel_reason) <= 500),
  late_cancel_override boolean NOT NULL DEFAULT false,
  CHECK (status <> 'held' OR hold_expires_at IS NOT NULL),
  CHECK (status <> 'booked' OR booked_via IS NOT NULL),
  CHECK ((status = 'cancelled') = (cancelled_at IS NOT NULL)),
  -- The two rules that make double booking impossible, whatever the code does: a provider and a patient are each
  -- in at most one live (held or booked) appointment at a time. Concurrent bookings of one slot: one commits, the
  -- other gets exclusion_violation.
  CONSTRAINT one_live_appointment_per_provider
    EXCLUDE USING gist (provider_id WITH =, during WITH &&) WHERE (status IN ('held', 'booked')),
  CONSTRAINT one_live_appointment_per_patient
    EXCLUDE USING gist (patient_id WITH =, during WITH &&) WHERE (status IN ('held', 'booked'))
);
CREATE INDEX appointments_patient ON appointments (patient_id, lower(during));
CREATE INDEX appointments_expiring_holds ON appointments (hold_expires_at) WHERE status = 'held';

-- Patient verification attempts, for the lockout. subject_hash is sha256(name_key | date_of_birth): it groups the
-- attempts on one person without storing what was typed.
CREATE TABLE verification_attempts (
  id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  key_id       text NOT NULL REFERENCES api_keys (id),
  -- HMACs (keyed with the signing secret) of the name + birth date and of the name alone; never the details.
  subject_hash bytea NOT NULL CHECK (octet_length(subject_hash) = 32),
  name_hash    bytea NOT NULL CHECK (octet_length(name_hash) = 32),
  succeeded    boolean NOT NULL,
  at           timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX verification_attempts_subject ON verification_attempts (subject_hash, at);
CREATE INDEX verification_attempts_key ON verification_attempts (key_id, at);
CREATE INDEX verification_attempts_name ON verification_attempts (name_hash, at);

CREATE TYPE handoff_urgency AS ENUM ('routine', 'soon', 'urgent');

CREATE TABLE staff_handoffs (
  id             uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  created_by_key text NOT NULL REFERENCES api_keys (id),
  patient_id     int REFERENCES patients (id),
  topic          text NOT NULL CHECK (topic IN ('billing', 'clinical_question', 'records', 'scheduling', 'prescription', 'other')),
  urgency        handoff_urgency NOT NULL,
  summary        text NOT NULL CHECK (length(summary) BETWEEN 1 AND 1000),
  callback_phone text CHECK (callback_phone ~ '^[0-9]{10}$'),
  emergency_flag boolean NOT NULL DEFAULT false,
  status         text NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'closed')),
  created_at     timestamptz NOT NULL DEFAULT now()
);

-- Clinic documents, chunked by section. Chunks that look like instructions to an AI are kept (so staff can see what
-- was caught) but quarantined: search never returns them.
CREATE TABLE kb_documents (
  slug        text PRIMARY KEY CHECK (slug ~ '^[a-z0-9-]+$'),
  title       text NOT NULL,
  source      text NOT NULL,
  sha256      text NOT NULL,
  ingested_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE kb_chunks (
  id                bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  doc_slug          text NOT NULL REFERENCES kb_documents (slug) ON DELETE CASCADE,
  ordinal           int NOT NULL,
  section           text NOT NULL,
  anchor            text NOT NULL,
  content           text NOT NULL,
  tsv               tsvector GENERATED ALWAYS AS (
                      setweight(to_tsvector('english', section), 'A') || setweight(to_tsvector('english', content), 'B')
                    ) STORED,
  embedding         vector(384) NOT NULL,
  quarantined       boolean NOT NULL DEFAULT false,
  quarantine_reason text,
  UNIQUE (doc_slug, ordinal),
  CHECK (quarantined = (quarantine_reason IS NOT NULL))
);
CREATE INDEX kb_chunks_tsv ON kb_chunks USING gin (tsv) WHERE NOT quarantined;
CREATE INDEX kb_chunks_embedding ON kb_chunks USING hnsw (embedding vector_cosine_ops) WHERE NOT quarantined;

-- Every tool call, refusal and sign-in failure. No names, birth dates or phone numbers: patient_id points at the
-- record, and detail holds only codes and ids.
CREATE TABLE audit_log (
  id             bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  at             timestamptz NOT NULL DEFAULT now(),
  key_id         text REFERENCES api_keys (id),
  tool           text NOT NULL,
  outcome        text NOT NULL CHECK (outcome IN ('ok', 'error', 'denied', 'emergency', 'locked')),
  error_code     text,
  patient_id     int REFERENCES patients (id),
  appointment_id uuid REFERENCES appointments (id),
  detail         jsonb NOT NULL DEFAULT '{}'::jsonb
);
CREATE INDEX audit_log_at ON audit_log (at DESC);
CREATE INDEX audit_log_patient ON audit_log (patient_id, at DESC) WHERE patient_id IS NOT NULL;

CREATE FUNCTION audit_log_is_append_only() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  RAISE EXCEPTION 'audit_log is append-only';
END $$;
CREATE TRIGGER audit_log_append_only BEFORE UPDATE OR DELETE ON audit_log
  FOR EACH ROW EXECUTE FUNCTION audit_log_is_append_only();
CREATE TRIGGER audit_log_no_truncate BEFORE TRUNCATE ON audit_log
  FOR EACH STATEMENT EXECUTE FUNCTION audit_log_is_append_only();
