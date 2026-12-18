"""Answering a question, with or without retrieved passages.

Two backends:
- mlx: loads the model (and optionally the LoRA adapter) in-process with
  mlx-lm. This is how you run the fine-tuned model without exporting it.
- ollama: sends the prompt to a running Ollama server, e.g. a base model
  you already pulled or a fused fine-tune you imported.
"""

import json
import re
import urllib.request
from typing import Protocol

from .search import Hit

SYSTEM = (
    "You are a knowledgeable guide. Answer in at most three sentences. "
    "For a calculation, show the formula and the result with its unit. "
    "If you are not sure, say so instead of guessing."
)
# The passages are reference material, not a cage: an earlier prompt said
# "use only the passages", and the model then refused questions whose
# answer needs a calculation or general knowledge the passages lack.
SYSTEM_RAG = (
    "You are a knowledgeable guide. You get numbered passages found by a "
    "search; some may be irrelevant. Use the relevant ones and cite them "
    "like [1] or [2][3]; ignore the rest. Where they do not cover the "
    "question, answer from your own knowledge without a citation. Answer "
    "in at most three sentences. For a calculation, show the formula and "
    "the result with its unit."
)


class Generator(Protocol):
    name: str

    def chat(self, messages: list[dict], max_tokens: int) -> str: ...


def build_messages(question: str, hits: list[Hit] | None) -> list[dict]:
    if not hits:
        return [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": question},
        ]
    passages = "\n\n".join(
        f"[{n}] ({h.chunk.title}, {h.chunk.citation})\n{h.chunk.text}"
        for n, h in enumerate(hits, start=1)
    )
    return [
        {"role": "system", "content": SYSTEM_RAG},
        {"role": "user", "content": f"Passages:\n\n{passages}\n\nQuestion: {question}"},
    ]


def strip_thinking(text: str) -> str:
    """Qwen3 can emit <think>...</think> before the answer; drop it, also
    when the token limit cut it off before </think>."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return re.sub(r"<think>.*", "", text, flags=re.DOTALL).strip()


class MlxGenerator:
    def __init__(self, model: str, adapter: str | None = None):
        from mlx_lm import load

        self.name = model + (f" + {adapter}" if adapter else "")
        self.model, self.tokenizer = load(model, adapter_path=adapter)

    def chat(self, messages: list[dict], max_tokens: int) -> str:
        from mlx_lm import generate

        prompt = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            # Qwen3 "thinking" writes long reasoning first; we want short
            # answers. Templates of other models ignore this flag.
            enable_thinking=False,
        )
        # No sampler given: greedy decoding, so runs are reproducible.
        out = generate(self.model, self.tokenizer, prompt, max_tokens=max_tokens)
        return strip_thinking(out)


class OllamaGenerator:
    def __init__(self, model: str, host: str = "http://localhost:11434"):
        self.name = f"ollama:{model}"
        self.model = model
        self.host = host.rstrip("/")

    def chat(self, messages: list[dict], max_tokens: int) -> str:
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0, "num_predict": max_tokens},
        }
        req = urllib.request.Request(
            f"{self.host}/api/chat",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=600) as resp:
            reply = json.load(resp)
        return strip_thinking(reply["message"]["content"])


def answer(
    gen: Generator, question: str, hits: list[Hit] | None, max_tokens: int = 400
) -> str:
    return gen.chat(build_messages(question, hits), max_tokens)
