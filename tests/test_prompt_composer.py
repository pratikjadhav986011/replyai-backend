from app.ai.prompt_composer import compose_prompt
from app.models.schemas import HistoryMessage


def hist(*texts: str) -> list[HistoryMessage]:
    return [HistoryMessage(sender="A", text=t, direction="incoming") for t in texts]


class TestComposePrompt:
    def test_default_tones_when_none(self):
        prompt, tones = compose_prompt(
            message="hi",
            history=[],
            relationship="friend",
            tone=None,
            humanize_mode="natural",
            mood="neutral",
            summary="x",
        )
        assert tones == ["funny", "normal", "smart"]
        assert "funny" in prompt
        assert "smart" in prompt

    def test_specific_tone_repeats_three_times(self):
        prompt, tones = compose_prompt(
            message="hi",
            history=[],
            relationship="friend",
            tone="flirty",
            humanize_mode="natural",
            mood="neutral",
            summary="x",
        )
        assert tones == ["flirty", "flirty", "flirty"]
        assert "flirty" in prompt

    def test_anti_robotic_block_present(self):
        prompt, _ = compose_prompt(
            message="hi", history=[], relationship="friend",
            tone=None, humanize_mode="natural", mood="neutral", summary="x"
        )
        assert "As an AI" in prompt
        assert "Certainly" in prompt or "certainly" in prompt.lower()

    def test_humanize_block_included_when_not_off(self):
        prompt, _ = compose_prompt(
            message="hi", history=[], relationship="friend",
            tone=None, humanize_mode="chaotic_genz", mood="neutral", summary="x"
        )
        assert "chaotic_genz" in prompt
        assert "fr" in prompt.lower() or "ngl" in prompt.lower()

    def test_humanize_block_skipped_when_off(self):
        prompt, _ = compose_prompt(
            message="hi", history=[], relationship="friend",
            tone=None, humanize_mode="off", mood="neutral", summary="x"
        )
        assert "HUMANIZATION (off)" not in prompt

    def test_personality_block_included_when_not_none(self):
        prompt, _ = compose_prompt(
            message="hi", history=[], relationship="friend",
            tone=None, humanize_mode="natural", mood="neutral", summary="x",
            personality="meme_brain",
        )
        assert "meme_brain" in prompt

    def test_custom_instruction_included(self):
        prompt, _ = compose_prompt(
            message="hi", history=[], relationship="friend",
            tone=None, humanize_mode="natural", mood="neutral", summary="x",
            custom_instruction="reply with a movie quote",
        )
        assert "movie quote" in prompt

    def test_history_formatted_with_directions(self):
        h = [
            HistoryMessage(sender="Alice", text="hey", direction="incoming"),
            HistoryMessage(sender=None, text="yo", direction="outgoing"),
        ]
        prompt, _ = compose_prompt(
            message="?", history=h, relationship="friend",
            tone=None, humanize_mode="natural", mood="neutral", summary="x"
        )
        assert "Alice: hey" in prompt
        assert "Me: yo" in prompt

    def test_mood_guidance_for_sad(self):
        prompt, _ = compose_prompt(
            message="im sad", history=[], relationship="friend",
            tone=None, humanize_mode="natural", mood="sad", summary="x"
        )
        assert "Acknowledge feelings" in prompt
