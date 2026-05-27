"""Shared LLM client — Groq via OpenAI-compatible SDK.

Provides:
  • complete(prompt, model)            — one-shot completion
  • stream_complete(prompt, model)     — async generator of token deltas
  • parse_json_array(raw)              — JSON parsing helper

All callers go through here so model + endpoint configuration lives in one place.
"""
from __future__ import annotations

import json
from collections.abc import AsyncGenerator

from openai import AsyncOpenAI

from app.ai.router import FAST_MODEL, fallback_for
from app.core.config import settings

GROQ_BASE_URL = "https://api.groq.com/openai/v1"

client = AsyncOpenAI(
    api_key=settings.groq_api_key,
    base_url=GROQ_BASE_URL,
)


async def complete(
    prompt: str,
    *,
    model: str = FAST_MODEL,
    temperature: float = 0.9,
    max_tokens: int = 800,
) -> str:
    """One-shot completion with a single fallback retry on failure."""
    try:
        response = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content or ""
    except Exception:
        # Fallback once to a lighter/faster model
        fb = fallback_for(model)
        if fb == model:
            raise
        response = await client.chat.completions.create(
            model=fb,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content or ""


async def stream_complete(
    prompt: str,
    *,
    model: str = FAST_MODEL,
    temperature: float = 0.9,
    max_tokens: int = 800,
) -> AsyncGenerator[str, None]:
    """Stream completion tokens as they arrive. Yields raw delta strings.

    Falls back to a non-streaming call if streaming fails — still yields
    the full text as a single delta so the consumer protocol stays uniform.
    """
    try:
        stream = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
    except Exception:
        fb = fallback_for(model)
        if fb == model:
            raise
        # Fallback: emit full response as a single delta
        full = await complete(prompt, model=fb, temperature=temperature, max_tokens=max_tokens)
        if full:
            yield full


def parse_json_array(raw: str) -> list[dict]:
    """Parse a JSON array, stripping markdown code fences if present."""
    raw = raw.strip()
    if raw.startswith("```"):
        body = raw.split("\n", 1)[1] if "\n" in raw else raw[3:]
        raw = body.rsplit("```", 1)[0].strip()
        if raw.lower().startswith("json"):
            raw = raw.split("\n", 1)[1].strip() if "\n" in raw else raw[4:].strip()
    data = json.loads(raw)
    if not isinstance(data, list):
        raise ValueError("Expected JSON array")
    return data
