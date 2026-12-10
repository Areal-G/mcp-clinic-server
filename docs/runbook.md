# Runbook

How to run, configure and look after the server. Commands assume the Docker stack (`docker compose ...`) unless they
say otherwise; `clinic-mcp` is the same CLI inside the image or in a local virtual environment.

## Configuration

Read from the environment (and `.env` when run from source).

| Variable                | Default                  | What it does                                                           |
| ----------------------- | ------------------------ | ---------------------------------------------------------------------- |
| `DATABASE_URL`          | (required)               | Postgres as `clinic_app`, the runtime role                             |
| `SIGNING_SECRET`        | (required, 32+ chars)    | Signs patient references and confirmation request state                |
| `TRANSPORT`             | `http`                   | `http`, or `stdio` for a local client                                  |
| `HOST`, `PORT`          | `127.0.0.1`, `8000`      | Where HTTP listens (the image sets `0.0.0.0`)                          |
| `PUBLIC_URL`            | `http://localhost:8000`  | The address clients use; its host is allowed in the Host check         |
| `ALLOWED_HOSTS`         | (none)                   | More `Host` values to accept, comma-separated (`name:port`)            |
| `ALLOWED_ORIGINS`       | (none)                   | Browser origins to accept besides `PUBLIC_URL`                         |
| `API_KEY`               | (none)                   | stdio only: the key the local process acts as                          |
| `HOLD_MINUTES`          | `10`                     | How long a hold lasts for clients without dialogs                      |
| `VERIFICATION_MINUTES`  | `15`                     | How long a patient reference works                                     |
| `BOOKING_HORIZON_DAYS`  | `60`                     | Furthest bookable day                                                  |
| `MIN_LEAD_MINUTES`      | `60`                     | Nearest bookable time                                                  |
| `CALLS_PER_MINUTE`      | `120`                    | Per API key, per server process                                        |
| `EMBEDDING_MODEL`       | `BAAI/bge-small-en-v1.5` | Must match the model the documents were ingested with                  |
| `EMBEDDING_CACHE_DIR`   | (fastembed default)      | Where the model files are (`/models` in the image)                     |
| `LOG_LEVEL`             | `INFO`                   | `DEBUG`, `INFO`, `WARNING`, `ERROR`                                    |

Owner commands (`migrate`, `ingest`, `seed`, keys) use `OWNER_DATABASE_URL`, the database owner, never `clinic_app`.

## Start, stop, upgrade

```sh
docker compose up -d --build --wait   # setup runs migrate, app-role, ingest, seed --if-empty, register-key; then the server
docker compose logs -f clinic-mcp
docker compose down                   # keeps the database volume; add -v to delete it
```

An upgrade is the same `up --build`: `setup` applies new migrations (each once, checksummed) and re-ingests changed
documents before the new server starts. Migrations only ever add; a changed migration file stops `migrate` with a
checksum error rather than running twice.

## Health

- `GET /healthz`: the process is up. No database call.
- `GET /readyz`: the database answers within 2 seconds (503 otherwise). The Docker health check uses it.

## API keys

```sh
docker compose run --rm --entrypoint clinic-mcp setup create-key --name "Front desk tablet" \
  --scopes docs:read schedule:read appointments:write handoff:write --expires-days 90
docker compose run --rm --entrypoint clinic-mcp setup revoke-key <key id>
```

The key is printed once; only its SHA-256 is stored. Revocation takes effect on the next request. Scopes:

| Scope                   | Tools                                                                   |
| ----------------------- | ----------------------------------------------------------------------- |
| `docs:read`             | `search_clinic_info`, the `kb://` resources                             |
| `schedule:read`         | `list_providers`, `find_available_slots`                                |
| `appointments:write`    | `verify_patient`, `list_patient_appointments`, booking, confirming, cancelling |
| `appointments:override` | `staff_override` on `cancel_appointment` (inside the 24-hour window)    |
| `handoff:write`         | `request_staff_handoff`                                                 |

## Changing clinic documents

Edit or add Markdown in `knowledge/` (`# Title` on the first line, `## Section` headings), then:

```sh
docker compose run --rm --entrypoint clinic-mcp setup ingest --folder /app/knowledge
```

It prints what was added, updated, unchanged and removed, and every section it quarantined. To see quarantined
sections later:

```sql
SELECT doc_slug, anchor, quarantine_reason FROM kb_chunks WHERE quarantined;
```

A false alarm is fixed by rewording the section; nothing un-quarantines a section by hand.

## Looking into something

Every tool call leaves one `audit_log` row: key, tool, outcome (`ok`, `error`, `denied`, `emergency`, `locked`), error
code, patient and appointment ids, and a few non-identifying details. No question text, names or reasons.

```sql
-- What did one key do in the last hour?
SELECT at, tool, outcome, error_code, patient_id, appointment_id, detail
  FROM audit_log WHERE key_id = 'abcd123456' AND at > now() - interval '1 hour' ORDER BY id;

-- Verification lockouts today
SELECT key_id, count(*) FROM audit_log WHERE outcome = 'locked' AND at::date = current_date GROUP BY 1;

-- Emergencies flagged in handoffs
SELECT created_at, topic, summary FROM staff_handoffs WHERE emergency_flag ORDER BY created_at DESC;
```

A patient whose verification is paused can try again after 15 minutes (the next day, after 20 misses on their name
in a day); staff verify them on the phone meanwhile.
`[internal]` errors are logged with a traceback (`docker compose logs clinic-mcp`) and audited with error code
`internal`; the model only sees a generic message.

## Backups and retention

Back up the database with `pg_dump` (or your platform's snapshots) on the schedule your records policy sets. The
audit log is append-only by trigger, even for the owner, so retention is a deliberate job: export the rows past your
retention period, then remove them in a maintenance window with the trigger disabled
(`ALTER TABLE audit_log DISABLE TRIGGER audit_log_append_only`, and enable it again in the same transaction).

`verification_attempts` only needs a day of history for the pauses; keep a month for investigations and prune the
rest daily:

```sql
DELETE FROM verification_attempts WHERE at < now() - interval '30 days';
```

## Secrets

`.env` holds the database passwords, the signing secret and the demo keys. Rotating `SIGNING_SECRET` invalidates
outstanding patient references and pending confirmations (patients verify again); nothing stored depends on it.
Rotate the `clinic_app` password by changing `APP_DB_PASSWORD` in `.env`, then re-running setup (which runs
`clinic-mcp app-role` with the new value) and restarting the server with it:

```bash
docker compose up -d --force-recreate --wait setup clinic-mcp
```

A key that was revoked stays revoked: `register-key` refuses it, so a deployment that re-runs setup on every start
cannot bring it back. To replace a demo key, delete its line from `.env` and run `scripts/init-env.sh`.
