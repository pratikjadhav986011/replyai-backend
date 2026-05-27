"""End-to-end route tests via FastAPI TestClient. LLM is mocked."""


class TestHealth:
    def test_root(self, client):
        r = client.get("/")
        assert r.status_code == 200

    def test_health(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json() == {"status": "ok"}


class TestGenerateReplies:
    def test_returns_three_replies(self, client, mock_llm_replies):
        r = client.post("/api/generate-replies", json={"message": "where you at"})
        assert r.status_code == 200
        body = r.json()
        assert len(body["replies"]) == 3
        assert body["analysis"]["mood"] in {"neutral", "joking", "happy"}
        assert mock_llm_replies.called

    def test_rejects_empty_message(self, client):
        r = client.post("/api/generate-replies", json={"message": "   "})
        assert r.status_code == 400

    def test_full_payload(self, client, mock_llm_replies):
        r = client.post("/api/generate-replies", json={
            "message": "wanna grab coffee?",
            "history": [
                {"sender": "Alice", "text": "hey", "direction": "incoming"},
                {"text": "hi", "direction": "outgoing"}
            ],
            "relationship": "friend",
            "tone": "flirty",
            "humanize_mode": "casual",
            "personality": "flirty_texter",
            "custom_instruction": None
        })
        assert r.status_code == 200
        replies = r.json()["replies"]
        assert all(reply["tone"] == "flirty" for reply in replies)


class TestRewrite:
    def test_returns_variants(self, client, mock_llm_rewrite):
        r = client.post("/api/rewrite", json={
            "draft": "hey you free tonight",
            "styles": ["smarter", "funnier", "professional"]
        })
        assert r.status_code == 200
        body = r.json()
        assert body["original"] == "hey you free tonight"
        assert len(body["variants"]) == 3
        assert {v["style"] for v in body["variants"]} == {"smarter", "funnier", "professional"}

    def test_rejects_empty_draft(self, client):
        r = client.post("/api/rewrite", json={"draft": "", "styles": ["smarter"]})
        assert r.status_code == 400

    def test_rejects_empty_styles(self, client):
        r = client.post("/api/rewrite", json={"draft": "hi", "styles": []})
        assert r.status_code == 400


class TestStreaming:
    def test_stream_emits_phase_and_replies(self, client, mock_llm_replies):
        # New streaming uses real-token protocol: emit per-reply newlines
        from unittest.mock import patch
        async def fake_stream(prompt, **_):
            for chunk in ["nah escaping reality 😭\n", "on my way!\n", "I'm coming, be there shortly.\n"]:
                yield chunk
        with patch("app.ai.streaming.stream_complete", fake_stream):
            with client.stream("POST", "/api/generate-replies/stream", json={
                "message": "hello",
                "relationship": "friend"
            }) as resp:
                assert resp.status_code == 200
                body = "".join(resp.iter_text())

        # Must contain key SSE events from the new real-streaming protocol
        assert "event: phase" in body
        assert "event: detected_mood" in body
        assert "event: detected_intent" in body
        assert "event: model_selected" in body
        assert "event: reply_init" in body
        assert "event: reply_token" in body
        assert "event: reply_complete" in body
        assert "event: done" in body
