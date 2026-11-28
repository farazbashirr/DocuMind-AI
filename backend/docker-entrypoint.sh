#!/bin/sh
set -e

# Railway mounts a root-owned persistent volume. Prepare it as root, then drop
# to the unprivileged app user before migrations or Uvicorn run.
export DATA_DIR="${DATA_DIR:-/data}"

mkdir -p "$DATA_DIR" "$DATA_DIR/uploads" "$DATA_DIR/chroma"
chown -R 10001:10001 "$DATA_DIR"

exec gosu app "$@"
