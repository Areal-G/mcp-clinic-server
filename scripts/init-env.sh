#!/bin/sh
# Creates .env with fresh random secrets and two demo API keys. Safe to run again: it only fills values that are
# missing, empty or a placeholder (change-me), so existing passwords and keys keep working.
set -eu
cd "$(dirname "$0")/.."
touch .env
chmod 600 .env 2>/dev/null || true

random() { LC_ALL=C tr -dc "$1" </dev/urandom | head -c "$2"; }
api_key() { printf 'hfc_%s_%s' "$(random 'a-z0-9' 10)" "$(random 'A-Za-z0-9_-' 43)"; }

added=0
add() {
  current=$(grep "^$1=" .env | tail -n 1 | cut -d= -f2- || true)
  case "$current" in
    "" | change-me*)
      # Drop an empty or placeholder line (copied from .env.example), then add a real value.
      grep -v "^$1=" .env >.env.tmp || true
      mv .env.tmp .env
      printf '%s=%s\n' "$1" "$2" >>.env
      added=$((added + 1))
      ;;
  esac
}
add POSTGRES_PASSWORD "$(random 'A-Za-z0-9' 32)"
add APP_DB_PASSWORD "$(random 'A-Za-z0-9' 32)"
add SIGNING_SECRET "$(random 'A-Za-z0-9' 48)"
add DEMO_API_KEY "$(api_key)"
add STAFF_API_KEY "$(api_key)"
echo "Added $added value(s) to .env."
