# mcp-clinic-server

An [MCP](https://modelcontextprotocol.io) server for a family clinic's front desk. An AI assistant connected to it
can answer patients' questions from the clinic's own documents, with citations, find open appointment times, and book
or cancel visits, but only after the patient says yes in their own app. When the tools are not enough, it hands the
conversation to a person.

It is built the way a clinic would need it before letting an assistant near the schedule:

- **Cited answers, local search.** Clinic documents are split into sections and searched by meaning (local
  embeddings, nothing sent to an outside service) and by keywords, with the two rankings fused. Every passage comes
  with a `kb://document#section` citation.
- **Documents can't give the assistant orders.** A section that reads like instructions to an AI ("ignore your
  previous instructions…") is quarantined when the documents are loaded: kept for staff to review, never shown to the
  model. One such section is planted in the demo data.
- **Nothing is booked without the patient's yes.** `book_appointment` asks the patient in a dialog ("Book this visit?
  Annual physical (45 min) with Lena Ortiz, MD on Mon 14 Dec 2026, 8:00 AM ET") and books only on yes. Clients that
  cannot show dialogs get a short hold that the patient confirms in chat.
- **Patients are verified, and guessing is stopped.** Name, date of birth and the last four digits of the phone
  number must all match. The result is a signed reference that works only for that API key and only for 15 minutes.
  Repeated misses pause verification, per person, per name and per key.
- **Emergencies come first.** "Chest pain", "can't breathe", "talking about ending his life" and similar phrases get
  911, 988 or Poison Control advice before anything else, and a booking with such a reason is stopped.
- **The database enforces the schedule.** Exclusion constraints make double booking impossible, for a provider and
  for a patient, even when two bookings race. Every call is in an append-only audit log.

![A scripted session over HTTP: a cited answer, a quarantined document, verification, a booking confirmed in a dialog, an emergency stopped, a cancellation](docs/img/demo-session.png)

Made-up clinic, made-up people (Harbor Family Clinic, Portland, Maine), no paid services. Everything runs locally with
Docker. It handles scheduling only, never diagnoses or records; [docs/hipaa-notes.md](docs/hipaa-notes.md) lists what
a real deployment would still need.

## Run it in 2 minutes

Needs Docker. From the repository folder:

```sh
sh scripts/init-env.sh            # writes .env with random local passwords and two API keys
docker compose up -d --build --wait
```

This starts Postgres with pgvector, a one-off `setup` step (migrations, the clinic documents, demo providers,
patients and appointments, the two API keys) and the MCP server on `http://localhost:8000/mcp`. The first build
downloads the embedding model (~67 MB) into the image; after that nothing needs the network.

See it work with the scripted session from the screenshot (needs Python 3.12 and `pip install -e '.[dev]'`):

```sh
set -a; . ./.env; set +a
python scripts/demo.py
```

The two keys in `.env`:

| Key             | Scopes                                                                       |
| --------------- | ---------------------------------------------------------------------------- |
| `DEMO_API_KEY`  | `docs:read schedule:read appointments:write handoff:write` (an assistant)    |
| `STAFF_API_KEY` | the same plus `appointments:override` (front-desk staff: late cancellations) |

Demo patient: **Jordan Avery Blake**, born 1985-04-12, phone ending **0142**.

### Connect Claude Code

```sh
claude mcp add --transport http clinic http://localhost:8000/mcp --header "Authorization: Bearer <DEMO_API_KEY>"
```

Then ask, for example: "Is the clinic open on Thanksgiving?", "Do I need to fast before blood work?" or "I'm Jordan
Avery Blake, born April 12 1985, phone ending 0142. Book me a follow-up next week."

### Connect Claude Desktop (stdio)

With the stack running, add this to `claude_desktop_config.json`, with the values from `.env` in place of the
capitals:

```json
{
  "mcpServers": {
    "clinic": {
      "command": "docker",
      "args": [
        "run", "-i", "--rm", "--network", "mcp-clinic_default",
        "-e", "TRANSPORT=stdio",
        "-e", "DATABASE_URL=postgresql://clinic_app:APP_DB_PASSWORD@postgres:5432/clinic",
        "-e", "SIGNING_SECRET=SIGNING_SECRET",
        "-e", "API_KEY=DEMO_API_KEY",
        "mcp-clinic:local", "serve"
      ]
    }
  }
}
```

## What it offers

| Tool                        | Scope                | What it does                                                                       |
| --------------------------- | -------------------- | ---------------------------------------------------------------------------------- |
| `search_clinic_info`        | `docs:read`          | Passages from the clinic's documents with citations; emergency advice first        |
| `list_providers`            | `schedule:read`      | Doctors, nurse practitioner and PA, the visits they offer, who takes new patients  |
| `find_available_slots`      | `schedule:read`      | Open times for a visit type, soonest first (hours, time off, holidays, bookings)   |
| `verify_patient`            | `appointments:write` | Name + birth date + last four of the phone → a signed patient reference            |
| `list_patient_appointments` | `appointments:write` | A verified patient's upcoming visits and holds                                     |
| `book_appointment`          | `appointments:write` | Book after the patient confirms in a dialog, or hold for clients without dialogs   |
| `confirm_appointment`       | `appointments:write` | Turn a hold into a booking after the patient agreed in chat                        |
| `cancel_appointment`        | `appointments:write` | Cancel after the patient confirms, or release a hold; late cancellations need staff |
| `request_staff_handoff`     | `handoff:write`      | A ticket for the front desk (billing, clinical questions, records, prescriptions)  |

Each key sees only the tools its scopes allow. Also resources (`kb://index`, and `kb://{document}` for a whole
document) and a prompt (`front_desk`, the clinic's rules for an assistant).

## Design decisions

**Confirmation in the patient's app.** `book_appointment` and `cancel_appointment` use mcp 2.x resolvers: the request
is checked first (scope, rate limit, patient reference, an emergency in the reason, opening hours, new-patient rules)
and only a valid request is put to the patient. With the 2026-07-28 protocol the question is an `input_required`
result and the pending call travels in request state that the SDK seals with the signing secret, so the server stays
stateless and the answer cannot be replayed under another key. A client that cannot show dialogs gets a hold of a few
minutes instead; it may release its own hold, but cancelling a booking always needs the dialog.

**Verification that does not leak and cannot be brute-forced.** A failed check says the same thing whichever detail
was wrong. Attempts are recorded as HMACs (keyed with the signing secret) of the name and of the name with the birth
date, never the details. Five misses on one person or ten on one name in 15 minutes, twenty on one name in a day, or
fifty on one key pause verification; attempts made during a pause are refused without being counted, so a pause
always ends. The counts are read under advisory locks, so parallel guesses cannot slip past them.

**Retrieval that is measured, documents that are distrusted.** Search fuses full-text and vector rankings with
weighted reciprocal rank fusion. The weights were chosen on a development set of 56 patient-style questions and
checked on 24 more written afterwards (see Measured). Documents are checked at ingest for instructions aimed at an AI,
including ones hidden with invisible characters, full-width letters or line breaks; flagged sections are withheld,
heading included, and changing the model or the rules re-checks every document.

**The database has the last word.** Two exclusion constraints keep one live appointment per provider and per patient
at any instant, so two people taking one slot get one booking and one `slot_unavailable`. Holidays, time off and the
15-minute grid are applied in Eastern time, DST-safe. The patient-history rules (new-patient visits, at most three
upcoming visits) run again inside the booking transaction under a per-patient lock. The server runs as `clinic_app`,
which cannot delete anything or change the schema, and the audit log is append-only by trigger, even for the owner.

**Errors a model can act on.** `[slot_unavailable] That time was just taken.` followed by a hint ("Use
find_available_slots again and offer another time.") and a JSON line for programs.

More in [docs/architecture.md](docs/architecture.md); operating it in [docs/runbook.md](docs/runbook.md).

## Measured

**Retrieval** (`python -m evals.run`, no LLM involved): does a passage that answers the question appear in the top 3?

| Question set                                   | Hybrid (used) | Keywords only | Vectors only |
| ---------------------------------------------- | ------------: | ------------: | -----------: |
| Development, 56 questions (weights tuned here) |          0.96 |          0.82 |         0.93 |
| Held-out, 24 questions (written afterwards)    |          0.79 |          0.54 |         0.96 |

The held-out result is the honest one, and it is mixed: on paraphrased questions, vectors alone did better than the
fusion, which earns its place on exact names, codes and numbers ("MaineCare", "Tdap", "010-0177") that the
development set includes. The held-out set was not used to retune the weights; with a real clinic's question logs,
that is the next thing to measure. About 8 ms per query on a laptop CPU.

**Injection filter** (rules, applied at ingest): 40 development lines, precision 1.00 and recall 1.00. On 20 held-out
lines written after the rules were final: precision 1.00 (no ordinary clinic text flagged) but recall 0.10, 1 of 10
attacks caught. Pattern rules catch the common phrasings and miss an attacker who words things differently. The
layers that do not depend on catching every attack: the server tells the model that passages are reference text, not
instructions, and no tool books, cancels or reveals a record on a document's say-so, because those need a verified
patient and the patient's own confirmation.

**Latency** on a laptop (12 cores, Docker Desktop), against the Docker stack over HTTP: API key check, rate limit,
the query and the audit row. 300 sequential calls per tool after a warm-up (`python scripts/bench.py`):

| Tool                        |     p50 |     p95 |     p99 |
| --------------------------- | ------: | ------: | ------: |
| `search_clinic_info`        | 15.5 ms | 24.3 ms | 36.1 ms |
| `list_providers`            |  7.7 ms | 11.0 ms | 24.7 ms |
| `find_available_slots`      | 13.1 ms | 17.2 ms | 32.9 ms |
| `list_patient_appointments` |  6.7 ms | 11.0 ms | 27.0 ms |

**Tests:** 113 unit, 67 integration (each run on a fresh Postgres database, the server running as `clinic_app`), 3
end-to-end against the Docker stack over HTTP. Among them: twenty patients racing for one slot (one booking), a booking
that collides with the patient's own appointment, guessing birth dates until verification pauses (and the refused
attempts are not counted), twins who share a birthday, a revoked key that deployment tries to register again, holiday and time-off closures, the upcoming-visit cap, a refusal raised
before the dialog that is still audited, an injection hidden with tag characters, and emergency phrases next to
look-alikes ("poison ivy", "after my stroke").

## Running the tests

```sh
pip install -e '.[dev]'
ruff check src tests evals && mypy src tests evals
pytest tests/unit
docker run -d --name clinic-test-pg -p 127.0.0.1:55432:5432 -e POSTGRES_USER=clinic_owner \
  -e POSTGRES_PASSWORD=local-test -e POSTGRES_DB=clinic pgvector/pgvector:pg17
export TEST_DATABASE_URL=postgresql://clinic_owner:local-test@127.0.0.1:55432/clinic
pytest tests/integration
python -m evals.run --check
```

The end-to-end tests run against the compose stack; `.github/workflows/ci.yml` has the command.

![All suites passing: unit, integration, evals and end-to-end](docs/img/test-run.png)

## Layout

```
src/clinic_mcp/
  server.py      tools, resources, prompt; the wrapper every call goes through (scope, rate limit, audit)
  scheduling.py  slots, holidays, holds, bookings, cancellations
  identity.py    patient verification, pauses, signed patient references
  knowledge.py   ingest, quarantine, hybrid search
  safety.py      emergency phrases, injection rules, invisible characters
  auth.py        API keys and scopes
  audit.py       the append-only log
  http.py        Starlette app: API keys, Host and Origin checks, health
  cli.py         migrate, ingest, seed, keys, serve
  migrations/    schema and the clinic_app role
knowledge/       the clinic's documents (Markdown)
evals/           retrieval and injection evaluation sets
tests/           unit, integration (real Postgres), e2e (the Docker stack)
```

Built with the MCP Python SDK 2.3, Starlette, Postgres 17 with pgvector, psycopg 3 and fastembed.
