from nn_rag.corpus import chunk_corpus, chunk_document, load_documents


def test_strips_gutenberg_and_reads_title(corpus):
    docs = {d.name: d for d in load_documents(corpus)}
    assert set(docs) == {"flatland.txt", "sub/numbers.txt"}
    flat = docs["flatland.txt"]
    assert flat.title == "Flatland: A Romance of Many Dimensions"
    body = "\n".join(flat.lines)
    assert "START OF" not in body and "licence" not in body
    assert docs["sub/numbers.txt"].title == "numbers"


def test_chunks_keep_paragraphs_and_line_numbers(corpus):
    flat = load_documents(corpus)[0]
    chunks = chunk_document(flat, max_len=1000)
    assert len(chunks) == 1
    assert chunks[0].line == 7  # first body line in the file
    assert "clearer to you. Our Women" in chunks[0].text

    small = chunk_document(flat, max_len=20)
    assert [c.line for c in small] == [7, 10, 13]
    assert small[1].text.startswith("Our Women are Straight Lines.")
    assert small[2].citation == "flatland.txt:13"


def test_long_paragraph_is_split():
    from nn_rag.corpus import Document

    doc = Document("a.txt", "a", [" ".join(f"w{i}" for i in range(25))], 1)
    chunks = chunk_document(doc, max_len=10)
    assert [len(c.text.split()) for c in chunks] == [8, 8, 9]


def test_corpus_may_be_a_single_file(corpus):
    chunks = chunk_corpus(corpus / "flatland.txt", 1000)
    assert chunks[0].source == "flatland.txt"


def test_too_long_paragraph_splits_at_sentences_first():
    from nn_rag.corpus import Document

    para = "One two three. Four five six. Seven eight nine ten eleven twelve"
    doc = Document("a.txt", "a", [para], 1)
    assert [c.text for c in chunk_document(doc, max_len=6)] == [
        "One two three. Four five six.",
        "Seven eight nine ten eleven twelve",
    ]
    assert [c.text for c in chunk_document(doc, max_len=5)] == [
        "One two three.",
        "Four five six.",
        "Seven eight nine",
        "ten eleven twelve",
    ]
