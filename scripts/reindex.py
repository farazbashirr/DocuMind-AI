"""Rebuild the Chroma index from stored PDFs.

Usage (from backend/):
    ../.venv/bin/python ../scripts/reindex.py
    ../.venv/bin/python ../scripts/reindex.py --include-failed
    ../.venv/bin/python ../scripts/reindex.py --recreate

--recreate drops and recreates the vector collection before re-indexing.
Use it when changing the embedding provider/model/dimensions so the old
vectors are not mixed with the new ones.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

import chromadb
from app.core.config import Settings
from app.db.models import Document
from app.db.session import Database
from app.integrations.embeddings import build_embeddings
from app.integrations.vectorstore import VectorStore
from app.services.ingestion import ingest_document
from app.services.storage import LocalStorage
from chromadb.config import Settings as ChromaSettings
from sqlalchemy import select


async def main(include_failed: bool, recreate: bool) -> int:
    settings = Settings()
    settings.ensure_dirs()
    embeddings = build_embeddings(settings)
    if embeddings is None:
        provider = settings.embedding_provider
        key = "GOOGLE_API_KEY" if provider == "google" else "OPENAI_API_KEY"
        print(f"{key} is required.", file=sys.stderr)
        return 1

    db = Database(settings.sqlalchemy_url)
    client = chromadb.PersistentClient(
        path=str(settings.chroma_dir), settings=ChromaSettings(anonymized_telemetry=False)
    )
    if recreate:
        try:
            client.delete_collection(settings.chroma_collection)
            print(f"Dropped collection '{settings.chroma_collection}'.")
        except Exception:
            # Collection may not exist yet; that is fine.
            pass
    vectorstore = VectorStore.create(
        client=client,
        collection_name=settings.chroma_collection,
        embedding_model=settings.embedding_model,
        embedding_provider=settings.embedding_provider,
        dimensions=settings.embedding_dimensions,
    )
    storage = LocalStorage(settings.upload_dir)

    statuses = ["ready", "failed"] if include_failed else ["ready"]
    async with db.session() as session:
        result = await session.execute(select(Document).where(Document.status.in_(statuses)))
        documents = list(result.scalars().all())

    print(f"Re-indexing {len(documents)} document(s)...")
    failures = 0
    for document in documents:
        try:
            await ingest_document(
                document_id=document.id,
                db=db,
                settings=settings,
                embeddings=embeddings,
                vectorstore=vectorstore,
                storage=storage,
            )
            print(f"  ok   {document.filename} ({document.id})")
        except Exception as exc:
            failures += 1
            print(f"  fail {document.filename} ({document.id}): {exc}", file=sys.stderr)

    await db.dispose()
    print(f"Done. {len(documents) - failures} succeeded, {failures} failed.")
    return 0 if failures == 0 else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-failed", action="store_true")
    parser.add_argument("--recreate", action="store_true", help="drop and recreate the vector collection first")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main(args.include_failed, args.recreate)))
