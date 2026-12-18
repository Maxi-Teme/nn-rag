from nn_rag.corpus import Chunk
from nn_rag.generate import build_messages, strip_thinking
from nn_rag.search import Hit


def test_strip_thinking_also_when_cut_off():
    assert strip_thinking("<think>a\nb</think>\n\n40 W") == "40 W"
    assert strip_thinking("<think>P = I^2 R, so") == ""


def test_rag_prompt_allows_own_knowledge():
    hit = Hit(Chunk("a.txt", "Ohm's law", 3, "V = I R"), 1.0, 1, None)
    system, user = build_messages("What is 2 A through 10 ohm?", [hit])
    assert "own knowledge" in system["content"]
    assert "only" not in system["content"]
    assert "[1] (Ohm's law, a.txt:3)" in user["content"]
