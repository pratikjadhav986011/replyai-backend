"""Model routing policy.

Decides which Groq model handles a given request. We balance:
  • Latency (fast for casual replies)
  • Reasoning depth (smart for emotional / complex contexts)
  • Cost (lighter when nothing demands more)

Models can be expanded without touching call sites — the router is the
single place that decides.
"""
from __future__ import annotations

from app.models.schemas import Intent, Mood, Tone

# ────────────────────────────────────────────────────────────────────────────
# Registry — single source of truth for available models
# ────────────────────────────────────────────────────────────────────────────

FAST_MODEL = "llama-3.1-8b-instant"
SMART_MODEL = "llama-3.3-70b-versatile"  # available on Groq

# When a model fails (rate limit, timeout), fall back here.
FALLBACK_CHAIN: dict[str, str] = {
    SMART_MODEL: FAST_MODEL,
    FAST_MODEL: FAST_MODEL,  # already the floor
}


def fallback_for(model: str) -> str:
    return FALLBACK_CHAIN.get(model, FAST_MODEL)


# ────────────────────────────────────────────────────────────────────────────
# Policy
# ────────────────────────────────────────────────────────────────────────────

# Moods that warrant deeper empathy / nuance
HIGH_EMPATHY_MOODS: frozenset[Mood] = frozenset({"sad", "angry", "stressed", "romantic"})

# Intents where the response must be precise and considered
HIGH_STAKES_INTENTS: frozenset[Intent] = frozenset(
    {"argument", "support_request", "apology"}
)


def select_reply_model(*, mood: Mood, tone: Tone | None, intent: Intent) -> str:
    """Pick a model for reply generation."""
    if intent in HIGH_STAKES_INTENTS:
        return SMART_MODEL
    if mood in HIGH_EMPATHY_MOODS:
        return SMART_MODEL
    if tone in ("smart", "professional"):
        return SMART_MODEL
    return FAST_MODEL


def select_rewrite_model() -> str:
    """Rewrites benefit from the smarter model — quality > speed."""
    return SMART_MODEL
