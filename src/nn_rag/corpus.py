"""Reading a folder of .txt books and cutting them into chunks.

Both halves of the project use the same chunks, at different sizes: the
fine-tune wants long chunks (about 500 tokens) so the model sees context,
retrieval wants short ones (about 200 words) so a hit points at one idea.
"""

import re
from dataclasses import dataclass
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


def chunk_document(doc: Document, max_words: int) -> list[Chunk]:
    """Packs whole paragraphs into chunks of at most `max_words` words.

    A paragraph longer than `max_words` becomes several chunks on its own.
    Chunks never cross paragraph boundaries mid-way, so a chunk reads like
    a passage from the book rather than a random window.
    """
    chunks: list[Chunk] = []
    words: list[str] = []
    start = 0

    def flush() -> None:
        nonlocal words
        if words:
            chunks.append(Chunk(doc.name, doc.title, start, " ".join(words)))
            words = []

    for para in paragraphs(doc):
        para_words = para.text.split()
        if len(words) + len(para_words) > max_words:
            flush()
        if not words:
            start = para.line
        if len(para_words) > max_words:
            for i in range(0, len(para_words), max_words):
                chunks.append(
                    Chunk(
                        doc.name,
                        doc.title,
                        para.line,
                        " ".join(para_words[i : i + max_words]),
                    )
                )
            continue
        words.extend(para_words)
    flush()
    return chunks


def chunk_corpus(root: Path, max_words: int) -> list[Chunk]:
    return [c for doc in load_documents(root) for c in chunk_document(doc, max_words)]
