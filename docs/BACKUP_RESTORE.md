# Backup and restore guide

Scope: the supported single-instance deployment — one backend process, one
persistent local disk, SQLite + local persistent ChromaDB + local PDF uploads,
behind an HTTPS reverse proxy. This guide describes a manual procedure; no
automatic scheduler is implemented.

## What must be backed up

The application has three separate stores that form **one logical dataset**:

| Store | Default location | Contains |
| --- | --- | --- |
| SQLite database | `$DATA_DIR/app.db` | Documents (`sha256`, `storage_path`, status), ingestion jobs, conversations, messages, citation snapshots |
| ChromaDB vectors | `$DATA_DIR/chroma/` | Chunks, embeddings, page metadata, collection metadata (embedding provider/model/dimensions) |
| Uploaded PDFs | `$DATA_DIR/uploads/` | Original files referenced by `documents.storage_path` |

`DATA_DIR` defaults to the repository `data/` directory. If `DATABASE_URL`
points at a different SQLite file, back up that file instead of
`$DATA_DIR/app.db`.

### Why all three must be captured consistently

None of the stores can be restored from another one:

- A database row without its PDF produces `file_not_found` when opening a
  citation; a PDF without its row is orphaned storage.
- Vectors without the matching document row are unreachable through the API;
  a ready document without vectors returns no grounded answer.
- ChromaDB refuses to start if the collection's recorded embedding provider,
  model, or dimensions differ from the configured values, so a vector backup
  from a different configuration will fail loudly.
- Citation snapshots are stored in SQLite, but they link back to files in
  `uploads/`. Restoring one without the other yields broken historical links.

Back up all three **from the same point in time**, as a single unit.

## SQLite and WAL considerations

SQLite runs with `PRAGMA journal_mode=WAL`. Committed transactions may still
live in `app.db-wal` until a checkpoint, with coordination in `app.db-shm`.

**Copying only `app.db` while the application is running is not a reliable
backup.** It can omit recent commits or produce a database that depends on WAL
files that were not copied. Do not use a live single-file copy as a backup.

The reliable options are:

1. Stop the application (preferred for this deployment), then copy the whole
   `$DATA_DIR` tree, including any `app.db-wal`/`app.db-shm` files; or
2. Use the SQLite backup API (`sqlite3 ... ".backup ..."` / `.dump`) while the
   application is running, and still capture ChromaDB and uploads at a
   matching point in time.

## Safe backup procedure (writes stopped)

1. Announce a maintenance window and stop inbound traffic at the reverse proxy.
2. Stop the backend service and wait for it to exit. During shutdown the
   lifespan handler stops the ingestion worker and disposes database
   connections. Confirm no application process remains; in-flight ingestion
   jobs are reconciled on the next start.
3. (Optional, after the process has exited) checkpoint SQLite so the main
   database file contains all committed data:

   ```bash
   sqlite3 "$DATA_DIR/app.db" "PRAGMA wal_checkpoint(TRUNCATE);"
   ```

4. Create a timestamped destination **outside** `DATA_DIR`, for example
   `/var/backups/documind/2026-11-27T0200Z/`.
5. Copy all three stores with metadata preserved:

   ```bash
   cp -a "$DATA_DIR/app.db" "$DATA_DIR/app.db-wal" "$DATA_DIR/app.db-shm" "$BACKUP_DIR/" 2>/dev/null || true
   cp -a "$DATA_DIR/chroma" "$BACKUP_DIR/chroma"
   cp -a "$DATA_DIR/uploads" "$BACKUP_DIR/uploads"
   ```

   The optional WAL/SHM files should be absent after a clean shutdown; the
   `|| true` only tolerates their absence, not a copy failure of `app.db`.
6. Record a manifest and checksums:

   ```bash
   find "$BACKUP_DIR" -type f | sort > "$BACKUP_DIR/manifest.txt"
   sqlite3 "$BACKUP_DIR/app.db" "PRAGMA integrity_check;"
   sha256sum "$BACKUP_DIR"/app.db > "$BACKUP_DIR/app.db.sha256"
   ```

7. Copy the verified archive to separate/offsite storage. Keep provider API
   keys out of backups: they live in `.env`, outside `DATA_DIR`.

A filesystem or block-volume snapshot of the whole `DATA_DIR` is equally
acceptable when it captures all three stores atomically while the app is
stopped.

## Safe restore procedure (application stopped)

1. Stop inbound traffic and stop the backend service. Do not restore over a
   running application.
2. Preserve the current state instead of deleting it:

   ```bash
   mv "$DATA_DIR" "${DATA_DIR}.pre-restore-$(date -u +%Y%m%dT%H%M%SZ)"
   ```

3. Restore the backup into `DATA_DIR`, preserving ownership and permissions for
   the service user (e.g., `cp -a` followed by `chown -R`).
4. Verify before starting:

   ```bash
   sqlite3 "$DATA_DIR/app.db" "PRAGMA integrity_check;"
   diff <(find "$DATA_DIR" -type f | sort) "$BACKUP_DIR/manifest.txt"
   ```

5. Start the backend. Migrations run from the entrypoint (`alembic upgrade
   head`); the same schema revision must be present in the backup.
6. Run the post-restore checklist below. If anything fails, stop the app and
   restore the preserved `.pre-restore-*` directory.

## Backup retention recommendations

- Daily snapshots retained for 7 days, weekly for 4 weeks, monthly for 12
  months, with at least one offsite or immutable copy.
- Encrypt backups at rest and restrict access; they contain uploaded documents
  and conversation history.
- Verify a restore quarterly, and whenever the embedding provider/model,
  dimensions, chunking settings, or schema version changes.
- Record the backup timestamp and application version alongside each archive.

## Restore verification checklist

- [ ] `PRAGMA integrity_check;` returns `ok`.
- [ ] No partial/corrupt files; manifest and checksums match.
- [ ] Expected document, conversation, and message counts are present.
- [ ] ChromaDB collection metadata matches the configured embedding provider,
      model, and dimensions.
- [ ] Vector count is non-zero and consistent with documents' `chunk_count`
      values (`/api/v1/ready` reports `vectors_indexed`).
- [ ] A known PDF opens through `/api/v1/documents/{id}/file` at the cited page.
- [ ] A previously saved conversation loads with its citations intact.
- [ ] `GET /api/v1/health` returns 200 and `GET /api/v1/ready` returns 200.
- [ ] A new PDF upload transitions to `ready` (worker reconciles and indexes).
- [ ] Production docs remain disabled unless `DOCS_ENABLED=true` is set.
