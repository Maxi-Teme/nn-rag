"""Hybrid search: BM25 keywords plus dense sentence embeddings.

BM25 scores a passage by how many query words it contains, weighting rare
words more. It is exact and needs no model, but misses paraphrases
("four-sided shape" vs "square").

A dense encoder maps text to a vector so that texts with similar meaning
land close together; we score by cosine similarity. It catches
paraphrases but can drift to vaguely related passages.

Reciprocal rank fusion (RRF) merges the two ranked lists: a passage gets
1 / (60 + rank) from each list it appears in. Ranks, not raw scores, are
combined, so the two very different score scales need no calibration.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import bm25s
import numpy as np

from .corpus import Chunk, chunk_corpus

DEFAULT_EMBEDDER = "BAAI/bge-small-en-v1.5"
# bge models were trained with this instruction in front of queries (not
# passages). Other models want "" or their own prefix.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
INDEX_WORDS = 200
RRF_K = 60


class Embedder(Protocol):
    name: str

    def encode(self, texts: list[str], query: bool) -> np.ndarray:
        """Returns L2-normalised float32 vectors, one row per text."""
        ...


class SentenceEmbedder:
    """A pretrained encoder from Hugging Face via sentence-transformers.

    Runs on the Mac GPU (Metal, "mps") when available. The model is
    downloaded once into ~/.cache/huggingface.
    """

    def __init__(self, name: str = DEFAULT_EMBEDDER):
        from sentence_transformers import SentenceTransformer

        self.name = name
        self.model = SentenceTransformer(name)
        self.query_prefix = BGE_QUERY_PREFIX if "bge" in name.lower() else ""

    def encode(self, texts: list[str], query: bool) -> np.ndarray:
        if query:
            texts = [self.query_prefix + t for t in texts]
        vectors = self.model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=not query,
            convert_to_numpy=True,
        )
        return vectors.astype(np.float32)


@dataclass
class Hit:
    chunk: Chunk
    score: float
    bm25_rank: int | None  # 1-based, None if not in that list's top
    dense_rank: int | None


class Index:
    """Chunks plus their embeddings, saved as chunks.jsonl, embeddings.npy
    and meta.json in one folder. BM25 is rebuilt on load (seconds)."""

    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray, embedder: str):
        assert len(chunks) == len(embeddings)
        self.chunks = chunks
        self.embeddings = embeddings
        self.embedder = embedder
        self.bm25 = bm25s.BM25()
        self.bm25.index(_tokenize([c.text for c in chunks]), show_progress=False)

    @classmethod
    def build(cls, corpus: Path, embedder: Embedder) -> "Index":
        chunks = chunk_corpus(corpus, INDEX_WORDS)
        print(f"embedding {len(chunks)} chunks with {embedder.name}")
        embeddings = embedder.encode([c.text for c in chunks], query=False)
        return cls(chunks, embeddings, embedder.name)

    def save(self, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
        np.save(out / "embeddings.npy", self.embeddings)
        (out / "meta.json").write_text(json.dumps({"embedder": self.embedder}))

    @classmethod
    def load(cls, path: Path) -> "Index":
        with open(path / "chunks.jsonl", encoding="utf-8") as f:
            chunks = [Chunk(**json.loads(line)) for line in f]
        embeddings = np.load(path / "embeddings.npy")
        meta = json.loads((path / "meta.json").read_text())
        return cls(chunks, embeddings, meta["embedder"])

    def search_bm25(self, query: str, k: int) -> list[tuple[int, float]]:
        k = min(k, len(self.chunks))
        ids, scores = self.bm25.retrieve(_tokenize([query]), k=k, show_progress=False)
        return [
            (int(i), float(s)) for i, s in zip(ids[0], scores[0], strict=True) if s > 0
        ]

    def search_dense(self, query_vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        # Vectors are normalised, so the dot product is the cosine similarity.
        # A brute-force scan of 10k x 384 floats takes about a millisecond.
        scores = self.embeddings @ query_vec
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top]

    def search(
        self, query: str, embedder: Embedder | None, k: int = 5, pool: int = 50
    ) -> list[Hit]:
        """Hybrid search; BM25 only when `embedder` is None."""
        bm25 = self.search_bm25(query, pool)
        dense = []
        if embedder is not None:
            if embedder.name != self.embedder:
                raise SystemExit(
                    f"index was built with {self.embedder}, not {embedder.name}"
                )
            dense = self.search_dense(embedder.encode([query], query=True)[0], pool)
        return [
            Hit(self.chunks[i], score, ranks[0], ranks[1])
            for i, score, ranks in fuse(bm25, dense)[:k]
        ]


def fuse(
    *ranked: list[tuple[int, float]],
) -> list[tuple[int, float, list[int | None]]]:
    """Reciprocal rank fusion. Returns (id, rrf score, rank per list)."""
    scores: dict[int, float] = {}
    ranks: dict[int, list[int | None]] = {}
    for li, hits in enumerate(ranked):
        for rank, (i, _) in enumerate(hits, start=1):
            scores[i] = scores.get(i, 0.0) + 1.0 / (RRF_K + rank)
            ranks.setdefault(i, [None] * len(ranked))[li] = rank
    order = sorted(scores, key=lambda i: -scores[i])
    return [(i, scores[i], ranks[i]) for i in order]


def _tokenize(texts: list[str]) -> list[list[str]]:
    return bm25s.tokenize(
        texts, stopwords="english", return_ids=False, show_progress=False
    )
