"""Shared pytest fixtures + LLM stubs.

We never call the real Groq API in tests. The `mock_llm` fixture patches
`app.ai.llm.complete` so generate_replies / rewrite return canned JSON.
"""
import os

# Set a dummy API key BEFORE any app modules import config
os.environ.setdefault("GROQ_API_KEY", "test-key-not-used")

import json
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    from main import app
    return TestClient(app)


@pytest.fixture
def mock_llm_replies():
    """Patch the LLM call in replies.py to return 3 canned replies."""
    canned = json.dumps([
        {"text": "Sure thing"},
        {"text": "On my way"},
        {"text": "Be there in 5"}
    ])
    with patch("app.ai.replies.complete", new=AsyncMock(return_value=canned)) as m:
        yield m


@pytest.fixture
def mock_llm_rewrite():
    """Patch the LLM call in rewrite.py to return canned variants."""
    canned = json.dumps([
        {"style": "smarter", "text": "Could you free up tonight?"},
        {"style": "funnier", "text": "yo are u alive 😭"},
        {"style": "professional", "text": "Are you available this evening?"}
    ])
    with patch("app.ai.rewrite.complete", new=AsyncMock(return_value=canned)) as m:
        yield m
