"""Heuristic intent detection — sub-millisecond.

Identifies the conversational *intent* of the incoming message so the
prompt composer can give the model focused guidance (e.g. "this is a
scheduling question — give a concrete answer, not a feeling").
"""
from __future__ import annotations

import re

from app.models.schemas import HistoryMessage, Intent, Mood

QUESTION_STARTERS = re.compile(
    r"^(what|where|when|why|how|who|which|can|could|would|do|does|did|is|are|will|should)\b",
    re.IGNORECASE,
)

SCHEDULING = re.compile(
    r"\b(tonight|tomorrow|today|now|later|in (a|an|\d+) (min|hour|day)|"
    r"are you free|when (are|is) you|catch up|grab (coffee|lunch|dinner|drinks)|"
    r"meet|hang out|wyd)\b",
    re.IGNORECASE,
)

APOLOGY = re.compile(
    r"\b(sorry|my bad|didn'?t mean|apologies|i apologi[sz]e|forgive me|my fault)\b",
    re.IGNORECASE,
)

FLIRT_HINTS = re.compile(
    r"\b(miss you|thinking of you|cute|gorgeous|handsome|babe|love you|"
    r"can'?t stop thinking|sexy|hot)\b|😘|🥰|❤️|💕|😏",
    re.IGNORECASE,
)

PLANNING = re.compile(
    r"\b(let'?s|we should|wanna|shall we|how about|plan|what if we)\b",
    re.IGNORECASE,
)

SUPPORT_REQUEST = re.compile(
    r"\b(help|can you|need (advice|help|to talk)|don'?t know what to do)\b",
    re.IGNORECASE,
)

ARGUMENT = re.compile(
    r"\b(seriously|are you kidding|what the (hell|fuck)|wtf|how dare|"
    r"that'?s ridiculous|i can'?t believe)\b",
    re.IGNORECASE,
)


def detect_intent(message: str, mood: Mood, history: list[HistoryMessage] | None = None) -> Intent:
    """Return the most likely intent. Falls back to 'statement' if none match."""
    msg = message.strip()
    if not msg:
        return "statement"

    # Order matters — most specific first.
    if APOLOGY.search(msg):
        return "apology"
    if mood == "angry" and ARGUMENT.search(msg):
        return "argument"
    if SUPPORT_REQUEST.search(msg) and mood in ("sad", "stressed", "angry"):
        return "support_request"
    if FLIRT_HINTS.search(msg) or (mood == "romantic" and "?" in msg):
        return "flirting"
    if SCHEDULING.search(msg):
        return "scheduling"
    if PLANNING.search(msg):
        return "planning"
    # Question: ends with ? or starts with a wh-/aux word
    if msg.rstrip().endswith("?") or QUESTION_STARTERS.match(msg):
        return "question"
    return "statement"


INTENT_GUIDE: dict[Intent, str] = {
    "statement": "",
    "question": "They're asking something concrete. Give a real answer, not just a feeling.",
    "scheduling": "They want to plan a time. Be specific — propose or accept a time slot.",
    "apology": "They're apologizing. Be gracious, not dismissive. Briefly acknowledge.",
    "flirting": "They're flirting. Match the playful energy without being crude.",
    "planning": "They're proposing plans. Either commit or counter-propose concretely.",
    "support_request": "They need support. Validate first, offer help second. Don't problem-solve unless asked.",
    "argument": "They're upset and arguing. De-escalate without being condescending. Don't say 'calm down'.",
}
