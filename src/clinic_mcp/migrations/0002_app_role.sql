-- The server runs as clinic_app, which can do what the tools do and nothing else: no DDL, no deletes, no changes to
-- the audit log, and no access to the API key secrets beyond the lookup the sign-in needs. The owner role runs
-- migrations, ingestion, seeding and key management.

DO $$
BEGIN
  CREATE ROLE clinic_app NOLOGIN;
EXCEPTION WHEN duplicate_object OR unique_violation THEN
  NULL;
END $$;

GRANT USAGE ON SCHEMA public TO clinic_app;

GRANT SELECT ON api_keys, providers, visit_types, provider_visit_types, provider_hours, provider_time_off,
  patients, kb_documents, kb_chunks TO clinic_app;

GRANT SELECT, INSERT ON verification_attempts, staff_handoffs TO clinic_app;
GRANT SELECT, INSERT ON audit_log TO clinic_app;
GRANT SELECT, INSERT ON appointments TO clinic_app;
-- Who, when and which slot never change once written; only the lifecycle columns do.
GRANT UPDATE (status, hold_expires_at, booked_via, updated_at, cancelled_at, cancelled_by_key, cancel_reason,
  late_cancel_override) ON appointments TO clinic_app;
