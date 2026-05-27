"""Conversation energy detector.

Mood says WHAT they feel (sad / angry / joking).
Energy says HOW LOUD they're texting.

A "joking" mood with HIGH energy ("brooooo 😂😂😂 omg") demands a punchy,
playful reply with emojis. A "joking" mood with LOW energy ("haha", "lol")
demands something dry and short. Without an energy signal, the model often
defaults to the wrong intensity.

All heuristic, sub-millisecond.
"""
from __future__ import annotations

import re
from typing import Literal

from app.models.schemas import HistoryMessage

EnergyLevel = Literal["low", "chill", "medium", "high", "hyper"]

# ────────────────────────────────────────────────────────────────────────────
# Signals
# ────────────────────────────────────────────────────────────────────────────

EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F9FF"   # symbols & pictographs (incl. emoticons)
    "\u2600-\u27BF"            # misc symbols + dingbats
    "\U0001FA70-\U0001FAFF"   # symbols & pictographs extended-A
    "]",
    flags=re.UNICODE,
)
REPEATED_LETTER_RE = re.compile(r"([a-zA-Z])\1{2,}")  # 3+ same letter in a row
ALL_CAPS_WORD_RE = re.compile(r"\b[A-Z]{3,}\b")
EXCLAMATION_RE = re.compile(r"!")


def _score_message(text: str) -> int:
    """Return 0-100 energy score for a single message."""
    if not text:
        return 0
    length = max(1, len(text))
    score = 0

    # Emoji density (max +30)
    emojis = len(EMOJI_RE.findall(text))
    if emojis > 0:
        density = emojis / length * 100
        score += min(30, int(density * 6))

    # Exclamation marks (max +20)
    exclaims = len(EXCLAMATION_RE.findall(text))
    score += min(20, exclaims * 8)

    # Repeated letters (max +25): "yeahhh", "broooo"
    repeats = len(REPEATED_LETTER_RE.findall(text))
    score += min(25, repeats * 12)

    # ALL CAPS words (max +20)
    caps = len(ALL_CAPS_WORD_RE.findall(text))
    score += min(20, caps * 10)

    # Length penalty: short bursts feel more energetic, long paragraphs less
    if length < 15:
        score += 5

    return min(100, score)


def detect_energy(message: str, history: list[HistoryMessage]) -> EnergyLevel:
    """Detect dominant energy of the latest message + recent context.

    Current message gets 70% weight; recent history average gets 30%.
    This way a hyper current message dominates even when history is dry.
    """
    current = _score_message(message)
    recent_msgs = history[-3:] if history else []
    if recent_msgs:
        recent_avg = sum(_score_message(m.text) for m in recent_msgs) / len(recent_msgs)
    else:
        recent_avg = current  # no history, use current

    score = current * 0.7 + recent_avg * 0.3

    if score < 12:
        return "low"
    if score < 28:
        return "chill"
    if score < 50:
        return "medium"
    if score < 70:
        return "high"
    return "hyper"


# ────────────────────────────────────────────────────────────────────────────
# Prompt guidance
# ────────────────────────────────────────────────────────────────────────────

ENERGY_GUIDE: dict[EnergyLevel, str] = {
    "low": (
        "They're texting DRY — short, no emojis, low effort. Match it: 1-3 word "
        "replies, no exclamations, no emojis. Like 'k', 'cool', 'yeah'."
    ),
    "chill": (
        "Calm, conversational pace. Reply naturally, maybe one emoji at most. "
        "Don't over-perform energy."
    ),
    "medium": (
        "Normal back-and-forth. Light emoji ok. Match the casual rhythm."
    ),
    "high": (
        "They're animated — emojis, exclamations, slang. Match the energy. "
        "Be playful, use emojis, drop punctuation casually."
    ),
    "hyper": (
        "MAX energy — repeated letters, multiple emojis, ALL CAPS sometimes. "
        "Match it. 'broooo', 'omggggg', '😭😭😭'. Don't be subdued or your reply "
        "will feel out of place."
    ),
}


def energy_block(level: EnergyLevel) -> str:
    return f"ENERGY ({level}):\n  {ENERGY_GUIDE[level]}\n"
