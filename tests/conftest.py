from pathlib import Path

import numpy as np
import pytest

FLATLAND = """The Project Gutenberg eBook of Flatland

Title: Flatland: A Romance of Many Dimensions

*** START OF THE PROJECT GUTENBERG EBOOK FLATLAND ***

I call our world Flatland, not because we call it so,
but to make its nature clearer to you.

Our Women are Straight Lines.
Our Soldiers and Lowest Classes of Workmen are Triangles.

The Priests are Circles, and the highest class of all.

*** END OF THE PROJECT GUTENBERG EBOOK FLATLAND ***
licence text that must not be indexed
"""

NUMBERS = """Zero came to Europe from India through the Arabs.

Leonardo of Pisa wrote the Liber Abaci in 1202.
"""


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "corpus"
    (root / "sub").mkdir(parents=True)
    (root / "flatland.txt").write_text(FLATLAND)
    (root / "sub" / "numbers.txt").write_text(NUMBERS)
    return root


class BagOfWordsEmbedder:
    """Stands in for a real encoder: hashes words into a small vector."""

    name = "test-bow"

    def encode(self, texts, query):
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().split():
                out[row, hash(word.strip(".,?")) % 64] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


@pytest.fixture
def embedder():
    return BagOfWordsEmbedder()
