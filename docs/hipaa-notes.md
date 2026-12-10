# Notes for a real clinic (HIPAA)

This repository is a demonstration with invented patients. It is not a compliance product, and running it does not
make anyone HIPAA compliant. These notes record what the design already does with protected health information (PHI)
in mind and what a real deployment would still need.

## What the design does

- **Minimum necessary.** The tools expose scheduling only: names, birth dates and phone numbers are used to verify,
  never returned. No diagnoses, results, notes or bills are stored or shown. Visit reasons are short, free text and
  stored only on the appointment.
- **Access control.** Every request needs an API key; each key has scopes; the patient tools also need a patient
  reference from a matching verification, bound to that key and valid for 15 minutes.
- **Audit controls.** An append-only audit row for every tool call and every refusal, with the key, the outcome and
  the patient and appointment ids, but not the question text, names or reasons. Failed verifications are recorded
  as keyed hashes. Postgres logs errors tersely, so a failed insert does not copy a row into the server log.
- **Integrity.** Database constraints make double booking and inconsistent states impossible; the runtime role cannot
  delete rows or change the schema.
- **No outside services.** Embeddings run locally; no patient text is sent to a third party by this server.
- **Emergencies.** Medical, mental-health and poisoning phrases get 911, 988 or Poison Control advice first.

## What a real deployment still needs

- **A business associate agreement** with every party that handles PHI, including the hosting provider and the
  provider of the language model that reads the tool results. The model sees patient first names, appointment times
  and visit reasons.
- **Encryption in transit and at rest**: TLS in front of the server (this stack is plain HTTP on 127.0.0.1), encrypted
  database storage and backups.
- **The clinic's own scheduling system as the source of truth**, through its API, rather than this database.
- **A risk analysis**, workforce training, an incident process, and log retention set by the clinic's policy (six years
  is common for HIPAA documentation).
- **Stronger patient identity** where it matters (a patient portal sign-in), since knowledge-based verification is weak
  against people who know the patient.
- **Clinical review of the emergency phrases and the documents**, and a person who reads quarantined sections and
  staff handoffs every day.
