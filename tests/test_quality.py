from app.ai.quality import (
    clean_robotic_text,
    humanize_replies,
    realism_confidence,
    robotic_score,
)
from app.models.schemas import Reply


class TestCleanRoboticText:
    def test_clean_text_unchanged(self):
        cleaned, n = clean_robotic_text("hey what's up")
        assert cleaned == "hey what's up"
        assert n == 0

    def test_strips_certainly_opener(self):
        cleaned, n = clean_robotic_text("Certainly! I can help.")
        assert "certainly" not in cleaned.lower()
        assert n >= 1

    def test_strips_greetings(self):
        cleaned, n = clean_robotic_text("Greetings! How are you today?")
        assert "greetings" not in cleaned.lower()

    def test_softens_i_am_currently(self):
        cleaned, _ = clean_robotic_text("I am currently busy with work.")
        assert "currently" not in cleaned.lower()

    def test_strips_how_may_i_assist(self):
        cleaned, _ = clean_robotic_text("Sure. How may I assist you?")
        assert "how may i assist" not in cleaned.lower()

    def test_strips_feel_free_to(self):
        cleaned, _ = clean_robotic_text("Got it. Feel free to ask anything.")
        assert "feel free" not in cleaned.lower()

    def test_in_order_to_simplified(self):
        cleaned, _ = clean_robotic_text("In order to help, I need more info.")
        assert "in order to" not in cleaned.lower()
        assert "to" in cleaned.lower()

    def test_lowercases_after_opener_strip(self):
        cleaned, _ = clean_robotic_text("Of course! Sure thing.")
        # First letter should be lowercase casual after opener strip
        assert not cleaned[0].isupper() if cleaned else True

    def test_preserves_I_pronoun_capitalization(self):
        cleaned, _ = clean_robotic_text("Certainly! I will help.")
        # Strip "Certainly!" but keep "I" capitalized
        assert cleaned.startswith("I ")

    def test_empty_input(self):
        cleaned, n = clean_robotic_text("")
        assert cleaned == ""
        assert n == 0


class TestRoboticScore:
    def test_clean_zero(self):
        assert robotic_score("yeah on my way 😄") == 0

    def test_robotic_phrase_increases_score(self):
        assert robotic_score("As an AI, I think...") > 0

    def test_long_message_penalized(self):
        long_msg = " ".join(["word"] * 30)  # 30 words
        assert robotic_score(long_msg) > 0

    def test_multiple_robotic_phrases_compound(self):
        msg = "Certainly! As an AI, I'd be happy to assist."
        assert robotic_score(msg) >= 4


class TestRealismConfidence:
    def test_clean_high_confidence(self):
        score = realism_confidence("nah bro fr")
        assert 92 <= score <= 97

    def test_robotic_lower_confidence(self):
        score = realism_confidence("As an AI, I am happy to help.")
        assert score < 90

    def test_minimum_floor(self):
        msg = "As an AI, I'd be happy to assist. Certainly! Feel free to ask. In order to help."
        assert realism_confidence(msg) >= 60


class TestHumanizeReplies:
    def test_cleans_each_reply(self):
        replies = [
            Reply(tone="funny", text="Certainly! Coming in 5."),
            Reply(tone="normal", text="hey what's up"),
        ]
        cleaned, rewrites = humanize_replies(replies)
        assert rewrites >= 1
        assert "certainly" not in cleaned[0].text.lower()
        # The clean reply is left alone
        assert cleaned[1].text == "hey what's up"

    def test_falls_back_to_original_if_cleanup_empties(self):
        # An edge case: the entire reply IS robotic openers
        replies = [Reply(tone="funny", text="Greetings!")]
        cleaned, _ = humanize_replies(replies)
        # Should not return empty string — must preserve something
        assert cleaned[0].text != ""

    def test_rescores_after_cleanup(self):
        replies = [Reply(tone="funny", text="Certainly! All good.")]
        cleaned, _ = humanize_replies(replies)
        # After cleanup ("All good."), confidence should be high
        assert (cleaned[0].confidence or 0) >= 90
