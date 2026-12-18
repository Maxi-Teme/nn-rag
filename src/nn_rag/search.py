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
EMBED_BLOCK = 20_000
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
    """A folder with every chunk and two ways to search them.

    - chunks.jsonl, offsets.npy: the chunks, one JSON line each, and the
      byte offset of every line, so a hit is read from disk without
      loading the whole corpus (hundreds of MB for a large one).
    - embeddings.npy: one vector per chunk, memory-mapped on load.
    - bm25/: the BM25 index (bm25s), also memory-mapped.
    - meta.json: which embedder made the vectors.
    """

    def __init__(self, path: Path):
        self.path = path
        self.offsets = np.load(path / "offsets.npy")
        self.embeddings = np.load(path / "embeddings.npy", mmap_mode="r")
        self.embedder = json.loads((path / "meta.json").read_text())["embedder"]
        self.bm25 = bm25s.BM25.load(path / "bm25", mmap=True)
        self._file = open(path / "chunks.jsonl", "rb")  # noqa: SIM115

    def __len__(self) -> int:
        return len(self.offsets)

    def chunk(self, i: int) -> Chunk:
        self._file.seek(int(self.offsets[i]))
        return Chunk(**json.loads(self._file.readline()))

    @classmethod
    def build(cls, corpus: Path, embedder: Embedder, out: Path) -> "Index":
        """Chunks, embeds and indexes `corpus` into the folder `out`.

        All chunk texts are held in memory while building (about 3x the
        corpus size); searching later needs only a fraction of that.
        """
        out.mkdir(parents=True, exist_ok=True)
        texts, offsets = [], []
        with open(out / "chunks.jsonl", "wb") as f:
            for c in chunk_corpus(corpus, INDEX_WORDS):
                offsets.append(f.tell())
                f.write((json.dumps(asdict(c), ensure_ascii=False) + "\n").encode())
                texts.append(c.text)
        if not texts:
            raise SystemExit(f"no text found in {corpus}")
        np.save(out / "offsets.npy", np.array(offsets, dtype=np.int64))
        print(f"{len(texts):,} chunks; BM25 index")
        bm25 = bm25s.BM25()
        bm25.index(_tokenize_ids(texts), show_progress=False)
        bm25.save(out / "bm25")
        print(f"embedding {len(texts):,} chunks with {embedder.name}")
        vectors = np.lib.format.open_memmap(
            out / "embeddings.npy",
            mode="w+",
            dtype=np.float32,
            shape=(len(texts), embedder.encode(["x"], query=False).shape[1]),
        )
        # Blocks, so progress is visible and memory stays flat.
        for start in range(0, len(texts), EMBED_BLOCK):
            block = texts[start : start + EMBED_BLOCK]
            vectors[start : start + len(block)] = embedder.encode(block, query=False)
            print(f"  {start + len(block):,}/{len(texts):,}", flush=True)
        vectors.flush()
        del vectors
        (out / "meta.json").write_text(json.dumps({"embedder": embedder.name}))
        return cls(out)

    def search_bm25(self, query: str, k: int) -> list[tuple[int, float]]:
        k = min(k, len(self))
        ids, scores = self.bm25.retrieve(_tokenize([query]), k=k, show_progress=False)
        return [
            (int(i), float(s)) for i, s in zip(ids[0], scores[0], strict=True) if s > 0
        ]

    def search_dense(self, query_vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        # Vectors are normalised, so the dot product is the cosine similarity.
        # A brute-force scan of 1M x 384 floats takes well under a second.
        scores = self.embeddings @ query_vec
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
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
            Hit(self.chunk(i), score, ranks[0], ranks[1])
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


def _tokenize_ids(texts: list[str]):
    # Word ids plus one vocabulary: far less memory than lists of strings.
    return bm25s.tokenize(texts, stopwords="english", show_progress=True)
