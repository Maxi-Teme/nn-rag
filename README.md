# nn-rag

A private guide to your own books, running only on your Apple Silicon Mac.
It is the practical companion to [nn](https://github.com/Maxi-Teme/nn):
where nn builds every piece by hand to learn how it works, nn-rag uses
real pretrained models and libraries to get answers that are actually good.

It has two halves that you can use alone or together:

1. **Fine-tune:** continue training an open model (a Qwen3-8B variant by default) on
   your raw books with LoRA, so the knowledge ends up in its weights.
2. **Retrieve (RAG):** find the passages that answer a question and hand
   them to the model, so answers are correct and cite their source.

A small evaluation compares four setups on questions you write: base
model, fine-tuned model, and each of them with retrieval.

Everything stays local. Corpora, indexes, adapters and models live in
`data/` and `runs/`, which git ignores. Never commit them.

## Concepts in two minutes

**Why not train from scratch?** nn did, and its models reach about 12%
retrieval accuracy: a few megabytes of books cannot teach a model
English, let alone maths. A pretrained model has already learned language
from trillions of tokens; we only add your books on top.

**Continued pretraining.** The training data is your books as plain text.
The model does what it did in its original training: predict the next
token. No questions or labels are needed. Each passage is prefixed with
its book title, so the model associates facts with sources.

**LoRA.** Updating all 8 billion weights needs far more memory than a Mac
has. LoRA freezes the model and learns a small correction for some weight
matrices: instead of changing a 4096 x 4096 matrix `W`, it learns two thin
matrices `A` (4096 x 16) and `B` (16 x 4096) and uses `W + scale * A B`.
At rank 16 well under 1% of the parameters are trained. The result is a
small "adapter" folder (tens of MB) that is loaded on top of the base
model. With a 4-bit quantized base model this is called QLoRA.

**What fine-tuning does and does not do.** It teaches vocabulary, style
and the broad picture of a field. It recalls specific facts unreliably:
the model answers fluently and confidently, sometimes wrongly, and cannot
tell you where a fact came from. That is why the second half exists.

**Retrieval (RAG).** Books are cut into passages of about 200 words. For
each question we find the 5 best passages and put them into the prompt
with the instruction "answer only from these, cite them". The knowledge
then lives in the index, not the weights: exact, sourced, and a new book
is added in minutes without training.

**Hybrid search.** Two searchers vote:
- *BM25* scores passages by the question's words they contain, weighting
  rare words higher. Exact, but blind to paraphrase.
- *Dense embeddings*: a pretrained encoder (`BAAI/bge-small-en-v1.5`,
  33M parameters) maps each passage to a 384-number vector so that texts
  with similar meaning point in similar directions. Catches paraphrase,
  but can drift to vaguely related text. (nn's retrieval encoder is the
  same idea, trained from scratch.)
- *Reciprocal rank fusion* merges the two lists: each passage gets
  `1 / (60 + rank)` from every list it is in. Using ranks avoids comparing
  BM25 scores with cosine similarities.

## Setup (macOS, Apple Silicon)

Install [uv](https://docs.astral.sh/uv/), then:

```sh
git clone https://github.com/Maxi-Teme/nn-rag && cd nn-rag
uv sync
sh scripts/download_maths_corpus.sh      # 7 public-domain maths books, 4 MB
```

Any folder of `.txt` files works as a corpus, in subfolders too. A file is
either one book (Project Gutenberg licence headers are stripped) or many
documents separated by a line `<|endoftext|>`, the format of
[nn](https://github.com/Maxi-Teme/nn)'s `build_corpus`. Such a document is
titled by its first line, e.g. the Wikipedia article name. Files are read
one document at a time, so corpora of several GB work.

Models download from Hugging Face on first use into
`~/.cache/huggingface`: about 4.6 GB for the default 8B model and 130 MB for the
embedder.

## 1. Fine-tune

```sh
uv run nn-rag prepare data/corpus/maths --out runs/maths
```

This writes `runs/maths/data/{train,valid}.jsonl` and two training
configs: `runs/maths/lora.yaml` with the iterations for 2 epochs, and
`runs/maths/lora-quick.yaml`, the same with 200 iterations and its own
adapter folder `runs/maths/adapters-quick`. Every value is a starting
point, not a tuned one.

The default model is `mlx-community/Josiefied-Qwen3-8B-abliterated-v1-4bit`:
Qwen3-8B with its refusal behaviour removed and further fine-tuned, with
the same tokenizer and chat template. Any mlx-lm model works with
`--model`, e.g. the original `mlx-community/Qwen3-8B-4bit`.

Each training example is at most 512 tokens (`--max-tokens`), counted with
the model's own tokenizer, so nothing is truncated. Word counts are not
enough: in maths prose a word can cost 3 or more tokens. 5% of the
examples are held out for validation. `prepare` prints the total number
of training tokens.

Do the quick run first. It shows speed and memory, and gives an adapter
to check `ask` and `eval` end to end before you spend hours:

```sh
uv run nn-rag train -c runs/maths/lora-quick.yaml
uv run nn-rag eval eval/questions.example.yaml --adapter runs/maths/adapters-quick
```

`nn-rag train` is `mlx_lm.lora --train` and takes all of its options. It
adds a line every 20 iterations with peak memory and iterations per
second, because mlx-lm's own display shows only tokens per second.
Divide the training tokens from `prepare` by the tok/s to estimate the
full run. Then start it:

```sh
uv run nn-rag train -c runs/maths/lora.yaml
```

Watch two numbers. *Train loss* should fall. *Val loss* is computed about
10 times per run on 25 held-out passages, and it should fall too. If it
starts rising while train loss keeps falling, the model is memorising
rather than learning. Stop, and use the checkpoint saved at the last good
validation (`runs/maths/adapters/00NNNNN_adapters.safetensors`, copied
over `adapters.safetensors`).

Memory: if peak memory gets close to your Mac's RAM, lower `num_layers`
in the config or `--max-tokens` in `prepare`, or use a smaller model such
as `--model mlx-community/Qwen3-4B-4bit`. mlx-lm also supports newer
models such as Qwen3.5 (e.g. `mlx-community/Qwen3.5-9B-MLX-4bit`). Check
any model with the quick run before committing hours to it.

Try it:

```sh
uv run nn-rag ask "What does Poincaré say about the axioms of geometry?" \
    --adapter runs/maths/adapters
```

## 2. Retrieval

```sh
uv run nn-rag index data/corpus/maths --out runs/maths/index
uv run nn-rag search "Are the axioms of geometry conventions?" --index runs/maths/index
```

`search` shows each passage with its source (`file:line`) and where it
ranked in BM25 and in dense search, so you can see what each searcher
contributes. Add `--bm25-only` to compare.

Answer with retrieval, fine-tuned or not:

```sh
uv run nn-rag ask "What shape are the priests in Flatland?" \
    --index runs/maths/index --adapter runs/maths/adapters
```

The answer cites passages as `[1]`, `[2]`, and the list below it maps
them to book and line.

## Large corpora: the electronics run

nn's `build_corpus` example writes an electronics and physics corpus to
`data/corpus/electronics/` in the nn repo (Wikipedia, Electronics
StackExchange, FineWeb-Edu, textbooks, manuals; about 234M tokens).

**Fine-tune on a sample.** Training runs at about 160 tokens per second,
roughly 0.6M tokens per hour, so all 234M tokens would take over two
weeks. `--sample-tokens` draws random whole documents up to a budget;
3.5M tokens is about 6 hours. With fresh data on every step, one epoch is
enough.

**Index everything.** Retrieval has no such limit: about 1M passages,
embedded in roughly 1.5 hours. The index keeps passages on disk and reads
only the hits, so `ask` starts in seconds. It takes about 3 GB of disk.

Overnight, from the nn-rag folder with nn next to it (`caffeinate` keeps
the Mac awake):

```sh
corpus=../nn/data/corpus/electronics
run=runs/electronics
uv run nn-rag prepare $corpus --out $run --epochs 1 --sample-tokens 3500000
uv run nn-rag train -c $run/lora-quick.yaml      # 10 min: check memory and loss
caffeinate -i sh -c "
  uv run nn-rag train -c $run/lora.yaml &&
  uv run nn-rag index $corpus --out $run/index &&
  uv run nn-rag eval eval/electronics.yaml --adapter $run/adapters \
      --index $run/index --report $run/eval.md
" 2>&1 | tee $run/overnight.log
```

`eval/electronics.yaml` has 21 household and electronics questions, most
needing a calculation or two facts combined (LED resistor, breaker
current, RCD, flyback diode, MOSFET gate threshold). In the morning, read
`runs/electronics/eval.md`.

## 3. Evaluate

Copy `eval/questions.example.yaml` and write questions you know the
answers to, with short strings a correct answer must contain. Then:

```sh
uv run nn-rag eval eval/questions.example.yaml \
    --adapter runs/maths/adapters --index runs/maths/index
```

This runs base, base + RAG, fine-tuned and fine-tuned + RAG, prints the
pass counts and writes every answer to `runs/eval.md`. String matching is
crude, so read the answers too. Expect RAG to win on facts; the
fine-tune's gain shows more in how it talks about the field.

## Ollama (optional)

To answer with a model you already run in Ollama, use `--ollama NAME`
instead of `--model`/`--adapter`, e.g. `--ollama qwen3:8b`.

To move the fine-tune into Ollama, fuse the adapter into a full-precision
copy of the model and import it:

```sh
uv run mlx_lm.fuse --model mlx-community/Josiefied-Qwen3-8B-abliterated-v1-4bit \
    --adapter-path runs/maths/adapters --save-path runs/maths/fused --dequantize
printf 'FROM ./runs/maths/fused\n' > runs/maths/Modelfile
ollama create maths-guide -f runs/maths/Modelfile --quantize q4_K_M
```

Dequantizing an 8B model takes about 16 GB of disk. Whether Ollama can
import the fused safetensors depends on its support for the architecture;
if it refuses, keep using the MLX backend, which needs no export.

## Code

| file | what |
| --- | --- |
| `src/nn_rag/corpus.py` | read .txt books, strip Gutenberg headers, chunk by paragraphs |
| `src/nn_rag/finetune.py` | MLX training data (token-measured chunks) and LoRA config |
| `src/nn_rag/train.py` | `nn-rag train`: mlx_lm.lora plus peak-memory reports |
| `src/nn_rag/search.py` | embeddings index, BM25, rank fusion |
| `src/nn_rag/generate.py` | prompts, MLX and Ollama backends |
| `src/nn_rag/evaluate.py` | question file, scoring, report |
| `src/nn_rag/cli.py` | the `nn-rag` command |

Tests use a toy embedder and no model downloads:

```sh
uv run pytest
uv run ruff check . && uv run ruff format --check .
```
