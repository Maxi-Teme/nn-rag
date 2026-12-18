"""Command line: nn-rag prepare | train | index | search | ask | eval."""

import argparse
import sys
from pathlib import Path

from . import evaluate, finetune
from .search import DEFAULT_EMBEDDER, Index


def main() -> None:
    if sys.argv[1:2] == ["train"]:
        # Everything after "train" goes to mlx_lm.lora unchanged.
        from . import train

        train.main(sys.argv[2:])
        return

    p = argparse.ArgumentParser(prog="nn-rag", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("prepare", help="write LoRA training data and config")
    s.add_argument("corpus", type=Path, help="folder of .txt files")
    s.add_argument("--out", type=Path, required=True, help="run folder")
    s.add_argument("--model", default=finetune.DEFAULT_MODEL)
    s.add_argument("--epochs", type=float, default=2.0)
    s.add_argument("--max-tokens", type=int, default=finetune.MAX_TOKENS)
    s.add_argument(
        "--sample-tokens",
        type=int,
        help="train on a random sample of documents of about this many tokens",
    )

    sub.add_parser(
        "train",
        help="LoRA training; takes mlx_lm.lora options, e.g. -c runs/maths/lora.yaml",
    )

    s = sub.add_parser("index", help="chunk and embed a corpus for retrieval")
    s.add_argument("corpus", type=Path)
    s.add_argument("--out", type=Path, required=True, help="index folder")
    s.add_argument("--embedder", default=DEFAULT_EMBEDDER)

    s = sub.add_parser("search", help="show the passages retrieval finds")
    s.add_argument("query")
    _index_args(s)

    s = sub.add_parser("ask", help="answer a question")
    s.add_argument("question")
    _model_args(s)
    s.add_argument("--index", type=Path, help="retrieve passages (RAG)")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--bm25-only", action="store_true")

    s = sub.add_parser("eval", help="compare setups on your questions")
    s.add_argument("questions", type=Path, help="YAML questions file")
    _model_args(s)
    s.add_argument("--index", type=Path, help="also run setups with retrieval")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--report", type=Path, default=Path("runs/eval.md"))

    args = p.parse_args()
    if args.command == "prepare":
        finetune.prepare(
            args.corpus,
            args.out,
            args.model,
            args.epochs,
            args.max_tokens,
            args.sample_tokens,
        )
    elif args.command == "index":
        from .search import SentenceEmbedder

        Index.build(args.corpus, SentenceEmbedder(args.embedder), args.out)
        print(f"wrote {args.out}")
    elif args.command == "search":
        index = Index(args.index)
        for n, h in enumerate(_search(index, args.query, args), start=1):
            ranks = f"bm25 #{h.bm25_rank or '-'}, dense #{h.dense_rank or '-'}"
            print(f"[{n}] {h.chunk.citation} ({ranks})")
            print(f"    {h.chunk.text[:300]}...\n")
    elif args.command == "ask":
        _ask(args)
    elif args.command == "eval":
        _eval(args)


def _index_args(s: argparse.ArgumentParser) -> None:
    s.add_argument("--index", type=Path, required=True)
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--bm25-only", action="store_true")


def _model_args(s: argparse.ArgumentParser) -> None:
    s.add_argument("--model", default=finetune.DEFAULT_MODEL)
    s.add_argument("--adapter", help="LoRA adapter folder from mlx_lm.lora")
    s.add_argument(
        "--ollama", metavar="NAME", help="use this Ollama model instead of MLX"
    )


def _embedder(index: Index, bm25_only: bool):
    if bm25_only:
        return None
    from .search import SentenceEmbedder

    return SentenceEmbedder(index.embedder)


def _search(index: Index, query: str, args):
    return index.search(query, _embedder(index, args.bm25_only), args.k)


def _generator(args, adapter: str | None):
    from .generate import MlxGenerator, OllamaGenerator

    if args.ollama:
        return OllamaGenerator(args.ollama)
    return MlxGenerator(args.model, adapter)


def _ask(args) -> None:
    from .generate import answer

    hits = None
    if args.index:
        hits = _search(Index(args.index), args.question, args)
    print(answer(_generator(args, args.adapter), args.question, hits))
    for n, h in enumerate(hits or [], start=1):
        print(f"  [{n}] {h.chunk.title}, {h.chunk.citation}")


def _eval(args) -> None:
    questions = evaluate.load_questions(args.questions)
    index = Index(args.index) if args.index else None
    embedder = _embedder(index, False) if index else None

    models = [("base", None)]
    if args.adapter:
        models.append(("fine-tuned", args.adapter))
    if args.ollama:
        models = [(f"ollama:{args.ollama}", None)]
    setups = [
        evaluate.Model(name, lambda a=adapter: _generator(args, a))
        for name, adapter in models
    ]
    evaluate.run(questions, setups, index, embedder, args.k, args.report)


if __name__ == "__main__":
    main()
