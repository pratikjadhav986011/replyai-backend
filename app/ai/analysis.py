"""Lightweight conversation analysis.

All detection is heuristic and synchronous — sub-millisecond. We never call
an LLM here so it adds zero perceived latency to the streaming pipeline.
"""
from __future__ import annotations

import re
from collections import Counter

from app.models.schemas import HistoryMessage, Mood, Relationship

# ────────────────────────────────────────────────────────────────────────────
# Mood detection
# ────────────────────────────────────────────────────────────────────────────

MOOD_KEYWORDS: dict[Mood, list[str]] = {
    "sad": [
        "terrible", "awful", "sucks", "depressed", "miserable", "cry",
        "crying", "heartbroken", "lonely", "sad", "😢", "😭", "💔", "😔"
    ],
    "angry": [
        "pissed", "mad", "furious", "hate", "wtf", "annoyed", "infuriating",
        "fed up", "ridiculous", "😠", "🤬", "😡"
    ],
    "excited": [
        "omg", "yayy", "yay", "finally", "can't wait", "cant wait", "let's go",
        "lets go", "🎉", "🥳", "😍", "🤩"
    ],
    "joking": [
        "lol", "lmao", "rofl", "haha", "lmaoo", "jk", "😂", "🤣", "💀", "😭"
    ],
    "stressed": [
        "anxious", "overwhelmed", "deadline", "swamped", "stressed",
        "burnt out", "no time", "😩", "😫", "😰"
    ],
    "romantic": [
        "love you", "miss you", "cutie", "babe", "honey", "darling", "sweetheart",
        "❤️", "😘", "🥰", "💕", "💖"
    ],
    "sarcastic": [
        "sure jan", "yeah right", "obviously", "/s", "totally", "right..."
    ],
    "happy": ["happy", "glad", "great", "awesome", "yes!", "😊", "🙂", "👍"],
}


def detect_mood(message: str, history: list[HistoryMessage]) -> Mood:
    """The current message dominates; recent history is a tiebreaker."""
    text = message.lower()
    history_text = " ".join(m.text for m in history[-3:]).lower()

    scores: Counter[Mood] = Counter()
    for mood, keywords in MOOD_KEYWORDS.items():
        for kw in keywords:
            if kw in text:
                scores[mood] += 2  # current message: 2x weight
            if kw in history_text:
                scores[mood] += 1

    if not scores:
        return "neutral"
    return scores.most_common(1)[0][0]


# ────────────────────────────────────────────────────────────────────────────
# Conversation summary (heuristic one-liner)
# ────────────────────────────────────────────────────────────────────────────

RELATIONSHIP_NOUN: dict[Relationship, str] = {
    "friend": "friends",
    "romantic": "partners",
    "professional": "colleagues",
    "family": "family members",
    "unknown": "people",
}

MOOD_DESCRIPTOR: dict[Mood, str] = {
    "neutral": "having a casual conversation",
    "happy": "in a positive mood",
    "excited": "excited about something",
    "sad": "going through a tough moment",
    "angry": "frustrated about something",
    "joking": "joking around",
    "stressed": "discussing stress or pressure",
    "romantic": "sharing affection",
    "sarcastic": "exchanging sarcasm",
}


def build_summary(
    relationship: Relationship,
    mood: Mood,
    history: list[HistoryMessage],
) -> str:
    """Build a short one-liner summary used in the prompt context block."""
    nouns = RELATIONSHIP_NOUN[relationship]
    descriptor = MOOD_DESCRIPTOR[mood]
    if not history:
        return f"Two {nouns} {descriptor}."

    # Pull the most repeated content noun for a topic hint (very rough)
    words = re.findall(r"\b[a-z]{4,}\b", " ".join(m.text.lower() for m in history))
    stopwords = {
        "this", "that", "with", "have", "your", "what", "from", "they",
        "them", "just", "like", "want", "going", "know", "think", "still",
        "really", "doing", "today", "tonight", "where", "when", "yeah",
    }
    content = [w for w in words if w not in stopwords]
    topic = Counter(content).most_common(1)
    if topic and topic[0][1] >= 2:
        return f"Two {nouns} {descriptor}, currently about \"{topic[0][0]}\"."
    return f"Two {nouns} {descriptor}."
