"""Build the model context and generate answers with Qwen."""

from typing import Any, cast

from .models import Chunk, MinimalSource

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"


def build_context(
    sources: list[MinimalSource],
    index_data: dict[str, Any],
) -> str:
    """Collect the text of the retrieved chunks, best first.

    Args:
        sources: Retrieved locations, in rank order.
        index_data: The loaded index.

    Returns:
        The chunk texts joined by a visible separator.
    """
    # Map every location to its text so lookups are instant
    # instead of scanning all 15738 chunks per source.
    chunks: list[Chunk] = index_data["chunks"]
    texts: dict[tuple[str, int, int], str] = {}
    for chunk in chunks:
        key = (chunk.file_path, chunk.first, chunk.last)
        texts[key] = chunk.text

    # Walk the sources in rank order: best evidence comes first.
    parts: list[str] = []
    for source in sources:
        key = (
            source.file_path,
            source.first_character_index,
            source.last_character_index,
        )
        if key in texts:
            parts.append(texts[key])

    return "\n\n--- SOURCE ---\n\n".join(parts)


class AnswerGenerator:
    """Wraps the local language model."""

    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        """Load the tokenizer and model into memory.

        Args:
            model_name: Hugging Face model identifier.

        Raises:
            RuntimeError: If torch or transformers is missing.
        """
        # Imported here, not at the top of the file: torch is
        # huge, and index/search never need it.
        try:
            import torch
            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer,
            )
        except ImportError as exc:
            raise RuntimeError(
                "Answer generation needs torch and transformers. "
                "Run 'uv sync' first."
            ) from exc

        self._torch: Any = torch

        # The tokenizer converts text to token ids and back.
        self._tokenizer: Any = AutoTokenizer.from_pretrained(
            model_name
        )

        # transformers' own type hints make mypy misread .to()
        # and .eval(). cast(Any, ...) says "this object is
        # dynamic" -- the methods do exist at runtime.
        self._model = cast(
            Any,
            AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float32,
            ),
        )
        self._model.to("cpu")  # campus machines have no GPU
        self._model.eval()     # inference mode, not training

    def answer(self, question: str, context: str) -> str:
        """Answer a question using only the supplied context.

        Args:
            question: The user's question.
            context: Text of the retrieved chunks.

        Returns:
            The generated answer text.
        """
        messages = [
            {
                "role": "system",
                "content": (
                    "Answer questions using only the supplied "
                    "context. Be concise and do not repeat the "
                    "prompt or answer."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Context:\n{context}\n\nQuestion: {question}"
                ),
            },
        ]

        # Format the messages the way Qwen expects.
        # enable_thinking=False stops Qwen3 emitting a long
        # chain of thought before the real answer.
        try:
            prompt = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            # Older transformers has no enable_thinking flag.
            prompt = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        # Text -> token ids. truncation guards the token budget.
        inputs = self._tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=4096,
        )

        # no_grad: we are not training, so skip gradient tracking.
        with self._torch.no_grad():
            output = self._model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,          # deterministic output
                repetition_penalty=1.05,  # discourage loops
                pad_token_id=self._tokenizer.eos_token_id,
            )

        # generate() returns prompt + answer. Drop the prompt.
        prompt_length = inputs["input_ids"].shape[1]
        new_tokens = output[0][prompt_length:]

        text = self._tokenizer.decode(
            new_tokens, skip_special_tokens=True
        )
        if isinstance(text, str):
            return text.strip()
        return str(text[0]).strip()
