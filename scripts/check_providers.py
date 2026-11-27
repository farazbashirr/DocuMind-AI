"""Manual provider connectivity check.

Usage (from backend/):
    ../.venv/bin/python ../scripts/check_providers.py --provider google
    ../.venv/bin/python ../scripts/check_providers.py --provider openai

This makes a real call to the configured provider and prints only the model
name, embedding dimension, and a short status. It never prints the API key.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.core.config import Settings
from app.integrations.embeddings import build_embeddings
from app.integrations.llm import build_llm


async def main(provider: str) -> int:
    settings = Settings()
    if settings.llm_provider != provider and settings.embedding_provider != provider:
        print(
            f"Provider '{provider}' is not selected (LLM={settings.llm_provider}, "
            f"EMBEDDING={settings.embedding_provider}).",
            file=sys.stderr,
        )
        return 1

    embeddings = build_embeddings(settings)
    llm = build_llm(settings)
    if embeddings is None or llm is None:
        key = "GOOGLE_API_KEY" if provider == "google" else "OPENAI_API_KEY"
        print(f"{key} is not configured.", file=sys.stderr)
        return 1

    vector = await embeddings.aembed_query("DocuMind connectivity check")
    print(
        f"embeddings ok: provider={provider} model={settings.embedding_model} "
        f"dimensions={len(vector)}"
    )

    response = await llm.ainvoke("Reply with exactly: OK")
    content = getattr(response, "content", "")
    print(f"chat ok: provider={provider} model={settings.chat_model} response={content!r}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--provider",
        choices=["google", "openai"],
        default="google",
        help="Provider to check (default: google).",
    )
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main(args.provider)))
