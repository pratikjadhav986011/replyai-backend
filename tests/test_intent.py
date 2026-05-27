from app.ai.intent import detect_intent
from app.models.schemas import HistoryMessage


def hist(text: str, direction: str = "incoming") -> HistoryMessage:
    return HistoryMessage(sender="X", text=text, direction=direction)


class TestDetectIntent:
    def test_apology(self):
        assert detect_intent("sorry about that, my bad", "neutral") == "apology"

    def test_question_with_mark(self):
        assert detect_intent("are you free tonight", "neutral") == "scheduling"
        assert detect_intent("are you ok", "neutral") == "question"

    def test_question_starter_no_mark(self):
        assert detect_intent("what time is it", "neutral") == "question"

    def test_scheduling(self):
        assert detect_intent("wanna grab coffee tomorrow", "neutral") == "scheduling"
        assert detect_intent("when are you free this week", "neutral") == "scheduling"

    def test_planning(self):
        assert detect_intent("let's go to the beach this weekend", "happy") == "planning"

    def test_flirting_via_keywords(self):
        assert detect_intent("miss you 😘", "neutral") == "flirting"

    def test_flirting_via_romantic_mood_question(self):
        assert detect_intent("are you thinking of me?", "romantic") == "flirting"

    def test_argument_requires_angry_mood(self):
        assert detect_intent("are you kidding me wtf", "angry") == "argument"
        # Same text, different mood → not argument
        assert detect_intent("are you kidding me wtf", "joking") == "question"

    def test_support_request_requires_negative_mood(self):
        assert detect_intent("can you help me", "stressed") == "support_request"
        # Same text, neutral mood → just a question
        assert detect_intent("can you help me", "neutral") == "question"

    def test_default_statement(self):
        assert detect_intent("ok cool", "neutral") == "statement"
