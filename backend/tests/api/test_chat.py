from __future__ import annotations

import json

from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient

from app.main import create_app
from tests.conftest import upload_and_ingest

RISK_TEXT = (
    "Supply chain disruption and currency volatility remain the largest risks "
    "for the company this quarter."
)


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    event_name: str | None = None
    for line in text.splitlines():
        if line.startswith("event: "):
            event_name = line.removeprefix("event: ")
        elif line.startswith("data: ") and event_name:
            events.append((event_name, json.loads(line.removeprefix("data: "))))
    return events


async def test_chat_returns_answer_and_citations(client, app, pdf_factory) -> None:
    document_id = await upload_and_ingest(
        client, app, pdf_factory([RISK_TEXT]), filename="risk.pdf"
    )

    response = await client.post(
        "/api/v1/chat",
        json={"question": "What is the largest risk?", "document_ids": [document_id]},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["answer"] == "Supply chain disruption is the main risk [1]."
    assert body["citations"]
    citation = body["citations"][0]
    assert citation["document_id"] == document_id
    assert citation["filename"] == "risk.pdf"
    assert citation["page"] == 1
    assert body["usage"]["prompt_tokens"] == 120
    assert app.state.llm.calls == 1

    conversation = await client.get(f"/api/v1/conversations/{body['conversation_id']}")
    assert conversation.status_code == 200
    messages = conversation.json()["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant"]
    assert messages[1]["citations"]


async def test_follow_up_uses_conversation_history(client, app, pdf_factory) -> None:
    document_id = await upload_and_ingest(client, app, pdf_factory([RISK_TEXT]))
    first = await client.post(
        "/api/v1/chat",
        json={"question": "What is the largest risk?", "document_ids": [document_id]},
    )
    conversation_id = first.json()["conversation_id"]

    second = await client.post(
        "/api/v1/chat",
        json={
            "question": "Can you summarize that?",
            "document_ids": [document_id],
            "conversation_id": conversation_id,
        },
    )
    assert second.status_code == 200
    assert second.json()["conversation_id"] == conversation_id
    assert app.state.llm.calls == 2

    conversations = await client.get("/api/v1/conversations")
    assert conversations.status_code == 200
    assert conversations.json()["total"] == 1
    assert conversations.json()["items"][0]["message_count"] == 4


async def test_chat_stream_emits_sse_events(client, app, pdf_factory) -> None:
    document_id = await upload_and_ingest(client, app, pdf_factory([RISK_TEXT]))
    response = await client.post(
        "/api/v1/chat/stream",
        json={"question": "What is the largest risk?", "document_ids": [document_id]},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")

    events = parse_sse(response.text)
    names = [name for name, _ in events]
    assert names[0] == "meta"
    assert "sources" in names
    assert "token" in names
    assert names[-1] == "done"

    answer = "".join(data["delta"] for name, data in events if name == "token")
    assert answer == "Supply chain disruption is the main risk [1]."
    done = events[-1][1]
    assert done["usage"]["completion_tokens"] == 12


async def test_chat_refuses_without_documents(client, app) -> None:
    response = await client.post("/api/v1/chat", json={"question": "What is the risk?"})
    assert response.status_code == 200
    body = response.json()
    assert body["citations"] == []
    assert "couldn't find" in body["answer"]
    assert app.state.llm.calls == 0


async def test_chat_rejects_document_that_is_not_ready(client, pdf_factory) -> None:
    upload = await client.post(
        "/api/v1/documents",
        files={"file": ("pending.pdf", pdf_factory([RISK_TEXT]), "application/pdf")},
    )
    document_id = upload.json()["id"]
    response = await client.post(
        "/api/v1/chat",
        json={"question": "What is the risk?", "document_ids": [document_id]},
    )
    assert response.status_code == 409
    assert response.json()["code"] == "document_not_ready"


async def test_chat_validates_question(client) -> None:
    response = await client.post("/api/v1/chat", json={"question": "   "})
    assert response.status_code == 422
    assert response.headers["content-type"].startswith("application/problem+json")
    assert response.json()["errors"]


async def test_conversation_rename_and_delete(client, app, pdf_factory) -> None:
    document_id = await upload_and_ingest(client, app, pdf_factory([RISK_TEXT]))
    response = await client.post(
        "/api/v1/chat",
        json={"question": "What is the risk?", "document_ids": [document_id]},
    )
    conversation_id = response.json()["conversation_id"]

    renamed = await client.patch(
        f"/api/v1/conversations/{conversation_id}", json={"title": "Risk review"}
    )
    assert renamed.status_code == 200
    assert renamed.json()["title"] == "Risk review"

    deleted = await client.delete(f"/api/v1/conversations/{conversation_id}")
    assert deleted.status_code == 204
    assert (await client.get(f"/api/v1/conversations/{conversation_id}")).status_code == 404


async def test_chat_requires_configuration(settings_factory) -> None:
    settings = settings_factory(openai_api_key=None, google_api_key=None)
    application = create_app(settings)
    async with LifespanManager(application):
        transport = ASGITransport(app=application)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post("/api/v1/chat", json={"question": "Hello?"})
            assert response.status_code == 503
            assert response.json()["code"] == "configuration_error"
