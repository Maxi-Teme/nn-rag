import pytest

from nn_rag.search import Index, fuse


def test_fuse_rewards_agreement():
    bm25 = [(1, 9.0), (2, 5.0), (3, 1.0)]
    dense = [(2, 0.9), (3, 0.8)]
    order = [i for i, _, _ in fuse(bm25, dense)]
    assert order[0] == 2  # high in both lists beats first in one
    ranks = {i: r for i, _, r in fuse(bm25, dense)}
    assert ranks[1] == [1, None]


def test_index_roundtrip_and_hybrid_search(corpus, embedder, tmp_path):
    Index.build(corpus, embedder, tmp_path / "index")
    loaded = Index(tmp_path / "index")
    assert len(loaded) == 2
    assert loaded.chunk(1).source == "sub/numbers.txt"

    hits = loaded.search("Who wrote the Liber Abaci?", embedder, k=2)
    assert hits[0].chunk.source == "sub/numbers.txt"
    assert hits[0].bm25_rank == 1

    bm25_only = loaded.search("priests circles", None, k=1)
    assert "Priests are Circles" in bm25_only[0].chunk.text


def test_rejects_other_embedder(corpus, embedder, tmp_path):
    index = Index.build(corpus, embedder, tmp_path / "index")
    embedder.name = "other"
    with pytest.raises(SystemExit):
        index.search("zero", embedder)
