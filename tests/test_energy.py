from app.ai.energy import detect_energy, energy_block
from app.models.schemas import HistoryMessage


def hist(text: str, direction: str = "incoming") -> HistoryMessage:
    return HistoryMessage(sender="X", text=text, direction=direction)


class TestDetectEnergy:
    def test_dry_one_word(self):
        assert detect_energy("k", []) == "low"
        assert detect_energy("yeah", []) == "low"

    def test_chill_short(self):
        assert detect_energy("ok cool", []) in ("low", "chill")

    def test_high_with_emoji_and_exclamations(self):
        result = detect_energy("brooo!! 😂😂", [])
        assert result in ("high", "hyper")

    def test_hyper_with_repeated_letters(self):
        result = detect_energy("OMGGGG broooo 😭😭😭!!!", [])
        assert result == "hyper"

    def test_caps_and_exclaim(self):
        # ALL CAPS + multiple exclaims
        result = detect_energy("YESSS! THIS IS AMAZING!!!", [])
        assert result in ("high", "hyper")

    def test_history_contributes_but_current_dominates(self):
        # History is dry, but current message is hyper
        history = [hist("k"), hist("ok"), hist("yeah")]
        assert detect_energy("OMGGG 😭😭😭!!!", history) in ("high", "hyper")

    def test_long_factual_message_low_energy(self):
        # Long sentence, no emojis, no exclaims = low energy
        result = detect_energy(
            "The meeting is scheduled for tomorrow at 3pm in conference room B.", []
        )
        assert result in ("low", "chill", "medium")


class TestEnergyBlock:
    def test_low_includes_dry_guidance(self):
        block = energy_block("low")
        assert "DRY" in block or "dry" in block.lower()
        assert "no emoji" in block.lower() or "no emojis" in block.lower()

    def test_hyper_includes_repeated_letters_guidance(self):
        block = energy_block("hyper")
        assert "broo" in block.lower() or "omg" in block.lower() or "max" in block.lower()

    def test_each_level_has_distinct_guidance(self):
        blocks = {lvl: energy_block(lvl) for lvl in ["low", "chill", "medium", "high", "hyper"]}
        # All must be non-empty and unique
        assert all(b for b in blocks.values())
        assert len(set(blocks.values())) == 5
