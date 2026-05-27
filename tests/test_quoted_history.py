"""Tests for quoted-message rendering in prompts."""
from app.ai.prompt_composer import compose_prompt
from app.models.schemas import HistoryMessage


def msg(text: str, *, direction: str = "incoming", sender: str = "Alice",
        quoted_text: str | None = None, quoted_sender: str | None = None) -> HistoryMessage:
    return HistoryMessage(
        sender=sender if direction == "incoming" else None,
        text=text,
        direction=direction,
        quoted_text=quoted_text,
        quoted_sender=quoted_sender,
    )


class TestQuotedHistoryRendering:
    def test_message_without_quote_renders_simply(self):
        history = [msg("hey what's up")]
        prompt, _ = compose_prompt(
            message="hi",
            history=history,
            relationship="friend",
            tone=None,
            humanize_mode="natural",
            mood="neutral",
            summary="x",
        )
        assert "Alice: hey what's up" in prompt

    def test_message_with_quote_renders_chain(self):
        history = [
            msg("are you free tonight?", sender="Alice"),
            msg(
                "yeah let's grab dinner",
                direction="outgoing",
                quoted_text="are you free tonight?",
                quoted_sender="Alice",
            ),
        ]
        prompt, _ = compose_prompt(
            message="great, where?",
            history=history,
            relationship="friend",
            tone=None,
            humanize_mode="natural",
            mood="neutral",
            summary="x",
        )
        assert "↪" in prompt
        assert "are you free tonight" in prompt
        assert "yeah let's grab dinner" in prompt

    def test_long_quote_truncated(self):
        long_quote = "x" * 500
        history = [
            msg(
                "ok",
                direction="outgoing",
                quoted_text=long_quote,
                quoted_sender="Bob",
            )
        ]
        prompt, _ = compose_prompt(
            message="?", history=history, relationship="friend",
            tone=None, humanize_mode="natural", mood="neutral", summary="x",
        )
        # Quote should be capped to 120 chars in our renderer
        assert "x" * 121 not in prompt

    def test_quote_without_sender_uses_fallback(self):
        history = [
            msg(
                "got it",
                direction="outgoing",
                quoted_text="meet at 7",
                quoted_sender=None,
            )
        ]
        prompt, _ = compose_prompt(
            message="?", history=history, relationship="friend",
            tone=None, humanize_mode="natural", mood="neutral", summary="x",
        )
        assert "earlier" in prompt
        assert "meet at 7" in prompt

    def test_mixed_messages(self):
        history = [
            msg("EWS central ka state?", sender="Bob"),
            msg("state cha bahutek", direction="outgoing"),
            msg(
                "non creamy lagto ka?",
                sender="Bob",
                quoted_text="state cha bahutek",
                quoted_sender="Me",
            ),
        ]
        prompt, _ = compose_prompt(
            message="confirm karto",
            history=history,
            relationship="friend",
            tone=None,
            humanize_mode="natural",
            mood="neutral",
            summary="x",
        )
        # All three messages should appear, plus the quote indicator on #3
        assert "EWS central" in prompt
        assert "state cha bahutek" in prompt
        assert "non creamy" in prompt
        assert "↪" in prompt
