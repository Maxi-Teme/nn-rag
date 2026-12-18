"""Comparing base model, fine-tuned model and either one plus retrieval.

The questions file is YAML you write yourself, about facts you know are in
your books:

    - question: What shape are the women in Flatland?
      expected: [line]

An answer passes when it contains every `expected` entry (case-
insensitive). An entry that is a list passes if any of its strings is in
the answer, for wording that varies:

    - question: What does an RCD compare to detect a fault?
      expected: [[live, line, phase], neutral]

That is crude, so the report also keeps every answer for you to read.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import yaml

from .generate import Generator, answer
from .search import Embedder, Index


@dataclass
class Question:
    question: str
    expected: list[list[str]]  # all entries must match; any string of one


@dataclass
class Model:
    name: str
    load: Callable[[], Generator]  # models are loaded one at a time


def load_questions(path: Path) -> list[Question]:
    raw = yaml.safe_load(path.read_text())
    return [
        Question(
            q["question"],
            [
                [str(a) for a in e] if isinstance(e, list) else [str(e)]
                for e in q["expected"]
            ],
        )
        for q in raw
    ]


# Models write numbers with units in many ways: "40 W", "40W", "40\\,W",
# "$40\\ \\text{W}$", "**40 W**", "40 W" with a thin space. Normalising
# removes LaTeX and markdown wrapping, and matching ignores all spaces.
_LATEX_WRAP = re.compile(r"\\(?:text|mathrm|mathbf|boxed|operatorname)\{([^{}]*)\}")
_LATEX_SPACE = re.compile(r"\\[,;:! ]|\\quad|~")


def normalise(text: str) -> str:
    text = _LATEX_WRAP.sub(r"\1", _LATEX_WRAP.sub(r"\1", text))
    text = _LATEX_SPACE.sub(" ", text)
    text = text.replace("\\Omega", "ohm").replace("Ω", "ohm").replace("\\times", "x")
    text = re.sub(r"[*$`_]", "", text)
    return re.sub(r"\s+", "", text).lower()  # \s covers no-break and thin spaces


def contains(text: str, needle: str) -> bool:
    """Substring match, but a number must not continue another number:
    "1s" is not found in "0.1s" or "21s"."""
    if not needle[:1].isdigit():
        return needle in text
    return re.search(r"(?<![\d.,])" + re.escape(needle), text) is not None


def passes(text: str, expected: list[list[str]]) -> bool:
    text = normalise(text)
    return all(any(contains(text, normalise(a)) for a in e) for e in expected)


def describe(expected: list[list[str]]) -> str:
    return ", ".join(" or ".join(e) for e in expected)


def run(
    questions: list[Question],
    models: list[Model],
    index: Index | None,
    embedder: Embedder | None,
    k: int,
    report: Path,
) -> None:
    hits = None
    if index is not None:
        hits = [index.search(q.question, embedder, k) for q in questions]

    results: dict[str, list[str]] = {}
    for model in models:
        gen = model.load()
        # Each model answers without passages and, given an index, with them.
        for rag in [False] if hits is None else [False, True]:
            name = model.name + (" + RAG" if rag else "")
            print(f"== {name}")
            answers = []
            for qi, q in enumerate(questions):
                text = answer(gen, q.question, hits[qi] if rag else None)
                ok = passes(text, q.expected)
                print(f"  [{'pass' if ok else 'FAIL'}] {q.question}")
                answers.append(text)
            results[name] = answers
        del gen  # free the model before loading the next one

    lines = ["# Evaluation", "", "| setup | passed |", "| --- | --- |"]
    for name, answers in results.items():
        n = sum(passes(a, q.expected) for a, q in zip(answers, questions, strict=True))
        lines.append(f"| {name} | {n}/{len(questions)} |")
    for qi, q in enumerate(questions):
        lines += ["", f"## {q.question}", "", f"Expected: {describe(q.expected)}"]
        if hits is not None:
            lines += ["", "Retrieved:"] + [
                f"- {h.chunk.citation} {h.chunk.title}" for h in hits[qi]
            ]
        for name, answers in results.items():
            mark = "pass" if passes(answers[qi], q.expected) else "FAIL"
            lines += ["", f"**{name}** ({mark}): {answers[qi]}"]
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[: 4 + len(results)]))
    print(f"wrote {report}")
