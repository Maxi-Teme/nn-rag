from nn_rag import evaluate
from nn_rag.search import Index


class EchoGenerator:
    """Answers with the passages it was given, or with nothing."""

    name = "echo"

    def chat(self, messages, max_tokens):
        return messages[-1]["content"] if "Passages" in messages[-1]["content"] else "?"


def test_rag_setup_beats_plain(corpus, embedder, tmp_path):
    questions = [evaluate.Question("Who wrote the Liber Abaci?", [["Leonardo"]])]
    index = Index.build(corpus, embedder, tmp_path / "index")
    report = tmp_path / "eval.md"
    models = [evaluate.Model("echo", EchoGenerator)]
    evaluate.run(questions, models, index, embedder, 2, report)
    text = report.read_text()
    assert "| echo | 0/1 |" in text
    assert "| echo + RAG | 1/1 |" in text
    assert "- sub/numbers.txt:1" in text


def test_passes_needs_every_expected_string():
    assert evaluate.passes("A straight LINE.", [["line"]])
    assert not evaluate.passes("A line.", [["line"], ["straight"]])
    assert evaluate.passes("The phase and neutral", [["live", "phase"], ["neutral"]])


def test_load_questions_accepts_alternatives(tmp_path):
    path = tmp_path / "q.yaml"
    path.write_text("- question: q\n  expected: [150, [ohm, Ω]]\n")
    (q,) = evaluate.load_questions(path)
    assert q.expected == [["150"], ["ohm", "Ω"]]


def test_passes_normalises_units_and_latex():
    expected = [["40 W", "40 watt"]]
    assert evaluate.passes("P = I²R = **40 watts**", expected)
    assert evaluate.passes(r"$P = \boxed{40\,\text{W}}$", expected)
    assert evaluate.passes("40\u202fW", expected)  # narrow no-break space
    assert not evaluate.passes("140 W", expected)
    assert evaluate.passes("tau = RC = 1 s", [["1 s"]])
    assert not evaluate.passes("tau = 0.1 s", [["1 s"]])


def test_report_lists_retrieved_titles(corpus, embedder, tmp_path):
    questions = [evaluate.Question("Who wrote the Liber Abaci?", [["Leonardo"]])]
    index = Index.build(corpus, embedder, tmp_path / "index")
    report = tmp_path / "eval.md"
    evaluate.run(
        questions, [evaluate.Model("echo", EchoGenerator)], index, embedder, 1, report
    )
    assert "- sub/numbers.txt:1 numbers" in report.read_text()
