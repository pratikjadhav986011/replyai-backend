from app.ai.analysis import build_summary, detect_mood
from app.models.schemas import HistoryMessage


def msg(text: str, direction: str = "incoming") -> HistoryMessage:
    return HistoryMessage(sender="X", text=text, direction=direction)


class TestDetectMood:
    def test_neutral_for_empty(self):
        assert detect_mood("hello", []) == "neutral"

    def test_sad_signal(self):
        assert detect_mood("today was terrible 😭", []) == "sad"

    def test_angry_signal(self):
        assert detect_mood("im so pissed wtf happened", []) == "angry"

    def test_excited(self):
        assert detect_mood("omg yayy finally 🎉", []) == "excited"

    def test_joking(self):
        assert detect_mood("lol that's hilarious 😂", []) == "joking"

    def test_romantic(self):
        assert detect_mood("miss you ❤️", []) == "romantic"

    def test_current_message_outweighs_history(self):
        history = [msg("such a great day"), msg("yay we did it")]
        # Current message says sad, history says happy — current wins (2x weight)
        assert detect_mood("this is awful, i'm crying 😭", history) == "sad"


class TestBuildSummary:
    def test_no_history(self):
        s = build_summary("friend", "joking", [])
        assert "friends" in s
        assert "joking around" in s

    def test_topic_extraction(self):
        history = [msg("about the project tomorrow"), msg("the project deadline"), msg("yes the project")]
        s = build_summary("professional", "stressed", history)
        assert "project" in s.lower()

    def test_relationship_inflection(self):
        s = build_summary("romantic", "happy", [])
        assert "partners" in s
