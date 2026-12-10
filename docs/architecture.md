# Architecture

## Pieces

```
  MCP client (Claude Desktop, Claude Code, any host)
        │  Streamable HTTP, Authorization: Bearer hfc_…        (or stdio, acting as one key)
        ▼
  Starlette app ─ /healthz, /readyz
        │  AuthenticationMiddleware (API key → principal) → 401 for anything else on /mcp
        │  DNS-rebinding protection (Host and Origin allow-lists)
        ▼
  MCPServer (mcp 2.3, stateless, JSON responses)
        │  tools/list filtered by the key's scopes
        │  every tool call: scope check → rate limit → work → audit row
        ├─ knowledge.py   hybrid search over the clinic's Markdown documents (Postgres FTS + pgvector)
        ├─ identity.py    patient verification, lockout, signed patient references
        ├─ scheduling.py  slots, holds, bookings, cancellations (the database prevents double booking)
        └─ audit.py       append-only audit log
        ▼
  Postgres 17 + pgvector    the server connects as clinic_app (no DELETE, no schema changes,
                            column-level UPDATE on appointments only)
```

The embedding model (`BAAI/bge-small-en-v1.5`, 384 dimensions, ONNX, runs on the CPU) is baked into the Docker
image; the server never calls an outside service.

## A booking, step by step

1. The model calls `verify_patient` with the full name, date of birth and the last four digits of the phone number.
   All three must match one record. The attempt is recorded (HMACs of the name and of the name with the birth date,
   keyed with the signing secret, never the text) whether it matches or not, before any error is raised. Misses
   pause verification: 5 on one name and birth date or 10 on one name in 15 minutes, 20 on one name in a day, or 50
   on one API key in 15 minutes. Attempts refused while paused are not counted, so a pause always ends.
2. The answer is a **patient reference**: `pv1.<payload>.<HMAC>`, holding the patient id, the API key id and an expiry
   (15 minutes). Every patient tool takes it. It is useless under another API key, after it expires, or if one
   character changes. The model never sees a patient id it could swap.
3. `find_available_slots` builds the 15-minute grid from each provider's weekly hours in Eastern time (DST-safe:
   local times stay put, UTC offsets move), removes time off, booked visits and live holds, and leaves out anything
   closer than an hour, further than 60 days, or on a holiday closure.
4. `book_appointment` runs three **resolvers** before the tool body (an mcp 2.x feature):
   - `prepare_booking` checks the scope, the patient reference, the reason (an emergency stops here with 911/988
     advice) and the plan: on the grid, inside the provider's hours, a visit type the provider offers, new-patient
     rules, the patient's upcoming-visit cap. Resolvers run before the body, so they repeat its scope and
     rate-limit checks; anything they refuse is raised by the body, which audits it. The patient-history rules run
     again inside the booking transaction, under a per-patient lock.
   - `client_can_ask` reads the client's capabilities.
   - `ask_to_book` asks the patient, in the client's own dialog, "Book this visit? Annual physical (45 min) with Lena Ortiz, MD on Mon 14 Dec 2026, 8:00 AM ET". The question is only asked for a valid request. With the 2026-07-28 protocol
     this is an `input_required` result; the pending call travels in request state that the SDK seals with the
     signing secret and binds to the API key, so it cannot be replayed under another key.
5. Yes → the booking is inserted in one transaction with its audit row. No, dismissed or closed → nothing is booked
   and the audit row records the answer. A client that cannot show dialogs gets a **short hold** instead (`HOLD_MINUTES`,
   10 by default) and must call `confirm_appointment` after the patient agrees in chat, or `cancel_appointment` to
   release it. Cancelling a booking always needs the dialog.

## What keeps two people out of one slot

Two exclusion constraints on `appointments`:

```sql
EXCLUDE USING gist (provider_id WITH =, during WITH &&) WHERE (status IN ('held', 'booked'))
EXCLUDE USING gist (patient_id  WITH =, during WITH &&) WHERE (status IN ('held', 'booked'))
```

`during` is a `tstzrange` `[start, end)`, so back-to-back visits do not overlap. No application lock, no
read-then-write race: the second insert fails with an exclusion violation, which becomes `[slot_unavailable]` worded
by which constraint fired ("that time was just taken" or "the patient already has a visit then"). Expired holds in the
way are swept in the same transaction, and every minute by a background task. The test suite races 20 patients for
one slot: exactly one wins, every time.

## Knowledge base

`clinic-mcp ingest` reads `knowledge/*.md`. Each `## ` section becomes a chunk (long sections split at paragraphs,
1,200 characters at most) with a citation like `kb://appointments-and-cancellations#cancellation-policy`. Unchanged
files are skipped by SHA-256; changed files are replaced; deleted files are removed, all in one transaction.

Search runs full-text (Postgres `tsvector`, section title weighted above body) and vector (pgvector HNSW, cosine) in
one SQL statement and fuses the two rankings with reciprocal rank fusion, keyword matches weighted 0.5. Measured on 56
questions in `evals/`: hybrid gets the right section first 85% of the time and in the top three 98% of the time;
vectors alone 84% / 95%, keywords alone 60% / 84%.

**Prompt injection.** Every section is checked before it is stored. Sections that read like instructions to an AI
("ignore your previous instructions", "you are now in staff mode", chat markup, "call the cancel_appointment tool",
"do not tell the patient", image links that would leak data, HTML comments, invisible characters) are stored with
`quarantined = true` and the reasons, kept for staff to review, and never returned: the search SQL and both indexes
exclude them, and `kb://{slug}` replaces them with a notice. The seeded `community-board.md` contains one.

The filter is a tripwire, not the defence: on 20 attacks written after it was finished, it caught one (see README).
What stops a successful injection from doing harm is that the server, not the model, enforces every rule that
matters: an assistant key cannot set `staff_override`, cannot cancel inside 24 hours, cannot book without the
patient's yes in their own dialog, and cannot act on a patient without a reference from a matching verification.
Search results also carry a note that they are reference text, not instructions.

## Emergencies

`safety.detect_emergency` looks for medical (chest pain, stroke signs, breathing, bleeding, anaphylaxis…), mental
health (suicide, self-harm) and poisoning phrases, after removing invisible characters. It is used in three places:
search questions (advice comes first in the result), booking reasons (the booking is refused with the advice) and
handoff summaries (urgency forced to urgent, flagged for staff). It deliberately prefers false alarms ("no chest pain,
just a cough" triggers it): one extra sentence of advice is cheap, a missed stroke is not.

## Data

| Table                                             | Holds                                                         | clinic_app may               |
| ------------------------------------------------- | ------------------------------------------------------------- | ---------------------------- |
| `api_keys`                                        | id, name, SHA-256 of the secret, scopes, expiry, revocation   | read                         |
| `providers`, `visit_types`, `provider_*`          | who works when, and offers what                               | read                         |
| `patients`                                        | name, folded name, birth date, phone                          | read                         |
| `appointments`                                    | `tstzrange`, status (held/booked/cancelled/expired), who/why  | read, insert, update 8 columns |
| `verification_attempts`                           | key, keyed hashes of the person and the name, success, time   | read, insert                 |
| `staff_handoffs`                                  | topic, urgency, summary, callback number, emergency flag      | read, insert                 |
| `kb_documents`, `kb_chunks`                       | documents, sections, `tsvector`, `vector(384)`, quarantine    | read                         |
| `audit_log`                                       | key, tool, outcome, error code, patient/appointment ids, JSON | read, insert (append-only)   |

Check constraints carry the state machine: a hold has an expiry, a booking says how it was confirmed, a cancelled row
has a cancel time and nothing else does. Migrations are numbered SQL files with checksums, applied under a session
advisory lock held across all of them, each in its own transaction.

## Choices and trade-offs

- **API keys, not OAuth.** The other MCP server in this portfolio (mcp-crm-server) does full OAuth 2.1 with Keycloak.
  A clinic front-desk integration is usually one assistant deployment talking to one server, so this one shows the
  simpler, common case done carefully: prefixed keys (`hfc_<id>_<secret>`), only a SHA-256 stored, constant-time
  comparison including for unknown ids, scopes per key, expiry and revocation, created and revoked from the CLI.
- **Stateless HTTP.** Every request stands alone (`stateless_http=True`, JSON responses), so the server can run as
  several replicas behind a load balancer with no sticky sessions. Confirmation dialogs still work because the
  2026-07-28 protocol carries the pending call in sealed request state instead of a server-side session.
- **Patients verified by knowledge, not by login.** Name + birth date + last four of the phone is what front desks ask
  on the phone. It is weak against someone who knows the patient, which is why the tools expose only scheduling, never
  clinical data, and why the lockout exists. A patient-portal deployment would put the patient's own sign-in here.
- **Local embeddings.** bge-small is 33M parameters and answers in about 8 ms per query on a laptop CPU, with no
  per-query cost and no patient question leaving the machine.
