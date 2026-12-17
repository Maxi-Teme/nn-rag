"""Reading a folder of .txt books and cutting them into chunks.

Both halves of the project use the same chunks, at different sizes: the
fine-tune wants long chunks (about 500 tokens) so the model sees context,
retrieval wants short ones (about 200 words) so a hit points at one idea.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

# Project Gutenberg wraps every book in a licence header and footer.
_GUTENBERG_START = re.compile(r"^\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG")
_GUTENBERG_END = re.compile(r"^\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG")
_TITLE = re.compile(r"^Title:\s*(.+)$")


@dataclass
class Document:
    name: str  # path relative to the corpus folder, e.g. "abbott-flatland.txt"
    title: str
    lines: list[str]  # body lines, without any Gutenberg header or footer
    first_line: int  # 1-based line number of lines[0] in the file


@dataclass
class Paragraph:
    line: int  # 1-based line number in the source file
    text: str  # hard line wraps joined with spaces


@dataclass
class Chunk:
    source: str
    title: str
    line: int  # where the chunk starts, for citations like "flatland.txt:812"
    text: str

    @property
    def citation(self) -> str:
        return f"{self.source}:{self.line}"


def load_documents(root: Path) -> list[Document]:
    """Reads every .txt file under `root` (or `root` itself if it is a file)."""
    paths = [root] if root.is_file() else sorted(root.rglob("*.txt"))
    if not paths:
        raise SystemExit(f"no .txt files found in {root}")
    base = root.parent if root.is_file() else root
    return [read_document(p, p.relative_to(base).as_posix()) for p in paths]


def read_document(path: Path, name: str) -> Document:
    # Gutenberg's "-8.txt" files are Latin-1; replacing bad bytes keeps
    # loading robust for any odd file.
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    title = Path(name).stem.replace("-", " ").replace("_", " ")
    start, end = 0, len(lines)
    for i, line in enumerate(lines):
        if m := _TITLE.match(line):
            title = m.group(1).strip()
        if _GUTENBERG_START.match(line):
            start = i + 1
        elif _GUTENBERG_END.match(line):
            end = i
            break
    return Document(name, title, lines[start:end], start + 1)


def paragraphs(doc: Document) -> list[Paragraph]:
    """Splits on blank lines and joins hard-wrapped lines."""
    out: list[Paragraph] = []
    buf: list[str] = []
    start = 0
    for i, line in enumerate(doc.lines):
        if line.strip():
            if not buf:
                start = doc.first_line + i
            buf.append(line.strip())
        elif buf:
            out.append(Paragraph(start, " ".join(buf)))
            buf = []
    if buf:
        out.append(Paragraph(start, " ".join(buf)))
    return out


Length = Callable[[str], int]


def word_count(text: str) -> int:
    return len(text.split())


def chunk_document(
    doc: Document, max_len: int, length: Length = word_count
) -> list[Chunk]:
    """Packs paragraphs into chunks with `length(chunk) <= max_len`.

    `length` counts words by default; the fine-tune passes the model's
    tokenizer instead, because the training limit is in tokens and maths
    prose (formulas, Greek, footnotes) can need 3 or more tokens per word.

    Chunks start at paragraph boundaries where possible, so a chunk reads
    like a passage from the book rather than a random window. A paragraph
    that is too long on its own is split at sentence ends, and a sentence
    that is too long at word boundaries.
    """
    chunks: list[Chunk] = []
    text, start = "", 0
    for para in paragraphs(doc):
        for piece in split_to_fit(para.text, max_len, length):
            joined = f"{text} {piece}" if text else piece
            if text and length(joined) > max_len:
                chunks.append(Chunk(doc.name, doc.title, start, text))
                joined = piece
            if joined == piece:
                start = para.line
            text = joined
    if text:
        chunks.append(Chunk(doc.name, doc.title, start, text))
    return chunks


_SENTENCE_END = re.compile(r"(?<=[.!?;:])\s+")


def split_to_fit(text: str, max_len: int, length: Length) -> list[str]:
    """Splits `text` into pieces that each satisfy `length(piece) <= max_len`.

    Only a single "word" longer than `max_len` stays too long; the trainer
    truncates it.
    """
    if length(text) <= max_len:
        return [text]
    sentences = _SENTENCE_END.split(text)
    if len(sentences) == 1:
        words = text.split()
        if len(words) == 1:
            return [text]
        # Equal parts, as few as the length allows; a part that still does
        # not fit is split again.
        n = min(len(words), -(-length(text) // max_len))
        bounds = [len(words) * i // n for i in range(n + 1)]
        sentences = [" ".join(words[a:b]) for a, b in pairwise(bounds)]
    return [p for s in sentences for p in split_to_fit(s, max_len, length)]


def chunk_corpus(root: Path, max_words: int) -> list[Chunk]:
    return [c for doc in load_documents(root) for c in chunk_document(doc, max_words)]
