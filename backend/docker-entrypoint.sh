#!/bin/sh
set -e

# Apply pending migrations before serving. Safe to re-run on every start.
alembic upgrade head

exec "$@"
