"""Anti-robotic quality system.

Two layers:
  1. POST-FILTER: scrub residual robotic phrases that slipped past prompt rules.
  2. REALISM SCORE: 0-100 confidence shown on each reply card.

The post-filter is conservative — it only rewrites phrases that are
unambiguously corporate-AI style. It never touches valid casual replies.
"""
from __future__ import annotations

import re

from app.models.schemas import Reply

# ────────────────────────────────────────────────────────────────────────────
# Detection patterns (used for scoring, NOT rewriting unless explicitly safe)
# ────────────────────────────────────────────────────────────────────────────

ROBOTIC_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bas an ai\b", re.I),
    re.compile(r"\bi'?d be happy to\b", re.I),
    re.compile(r"\bi am unable to\b", re.I),
    re.compile(r"\bi cannot\b", re.I),
    re.compile(r"\bcertainly[!,.]", re.I),
    re.compile(r"\bof course[!,.]", re.I),
    re.compile(r"\bi understand your concern\b", re.I),
    re.compile(r"\bplease let me know if\b", re.I),
    re.compile(r"\bfeel free to\b", re.I),
    re.compile(r"\bin order to\b", re.I),
    re.compile(r"\bhow may i (assist|help)\b", re.I),
    re.compile(r"\bi am currently\b", re.I),
    re.compile(r"\bi'?m currently\b", re.I),
    re.compile(r"\bgreetings\b", re.I),
]

ROBOTIC_OPENINGS: list[re.Pattern[str]] = [
    re.compile(r"^(certainly|sure thing|absolutely|of course)[!,. ]", re.I),
    re.compile(r"^(hello there|greetings)[!,.\s]", re.I),
]

# ────────────────────────────────────────────────────────────────────────────
# POST-FILTER: safe rewrites
# Each rule is (pattern, replacement, "rewrite description")
# Rules are CONSERVATIVE — they only fire on clear robotic phrasings.
# ────────────────────────────────────────────────────────────────────────────

SAFE_REWRITES: list[tuple[re.Pattern[str], str]] = [
    # Strip robotic openers entirely (the rest of the message is usually fine)
    (re.compile(r"^(certainly|absolutely|sure thing)[!,.]\s*", re.I), ""),
    (re.compile(r"^(hello there|greetings)[!,.\s]+", re.I), ""),
    (re.compile(r"^of course[!,]\s*", re.I), ""),
    # Soften "I am currently" → casual present tense
    (re.compile(r"\bi am currently\b", re.I), "i'm"),
    (re.compile(r"\bi'?m currently\b", re.I), "i'm"),
    # Cut customer-support tail
    (re.compile(r"\.?\s*how may i (assist|help) you\??", re.I), ""),
    (re.compile(r"\.?\s*please let me know if (there is anything|you have)[^.]*\.?", re.I), ""),
    (re.compile(r"\.?\s*feel free to (ask|reach out|contact)[^.]*\.?", re.I), ""),
    (re.compile(r"\bin order to\b", re.I), "to"),
]


def clean_robotic_text(text: str) -> tuple[str, int]:
    """Apply safe rewrites. Returns (cleaned_text, rewrite_count)."""
    if not text:
        return "", 0
    cleaned = text
    rewrites = 0
    for pattern, replacement in SAFE_REWRITES:
        new = pattern.sub(replacement, cleaned)
        if new != cleaned:
            rewrites += 1
            cleaned = new
    # Tidy whitespace introduced by deletions
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    # If the original capitalization was sentence-case but we stripped the opener,
    # lowercase the new first letter for natural texting feel.
    if rewrites > 0 and cleaned and cleaned[0].isupper() and len(cleaned) > 1 and not cleaned[1].isupper():
        # Only if next character isn't also uppercase (preserve acronyms)
        if not re.match(r"^I\b", cleaned):
            cleaned = cleaned[0].lower() + cleaned[1:]
    return cleaned, rewrites


# ────────────────────────────────────────────────────────────────────────────
# Realism scoring
# ────────────────────────────────────────────────────────────────────────────

def robotic_score(text: str) -> int:
    """Higher = more robotic. 0 = clean."""
    score = 0
    for p in ROBOTIC_PATTERNS:
        if p.search(text):
            score += 2
    for p in ROBOTIC_OPENINGS:
        if p.search(text):
            score += 1
    if len(text.split()) > 25:
        score += 1
    # Heavy punctuation in casual context is a robot tell
    if text.count(". ") >= 2:
        score += 1
    return score


def realism_confidence(text: str) -> int:
    """Map robotic_score to a 0-100 confidence."""
    score = robotic_score(text)
    if score == 0:
        return 92 + (sum(ord(c) for c in text) % 6)  # 92-97
    return max(60, 90 - score * 8)


def attach_confidence(replies: list[Reply]) -> list[Reply]:
    """Add a realism-based confidence to each reply."""
    return [
        Reply(tone=r.tone, text=r.text, confidence=realism_confidence(r.text))
        for r in replies
    ]


def humanize_replies(replies: list[Reply]) -> tuple[list[Reply], int]:
    """Apply the post-filter to all replies. Returns (replies, total_rewrites)."""
    out: list[Reply] = []
    total_rewrites = 0
    for r in replies:
        cleaned, n = clean_robotic_text(r.text)
        total_rewrites += n
        out.append(Reply(
            tone=r.tone,
            text=cleaned or r.text,  # fall back to original if cleanup nuked everything
            confidence=realism_confidence(cleaned or r.text)
        ))
    return out, total_rewrites
