import pickle
from pathlib import Path
from typing import Any

from .models import MinimalSource


DEFAULT_MODEL = "Qwen/Qwen3-0.6B"


class AnswerGenerator:
    """Generate grounded answers from retrieved source chunks."""

    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Answer generation requires torch and transformers. "
                "Run 'uv sync' first."
            ) from exc

        self._torch: Any = torch
        self._tokenizer: Any = AutoTokenizer.from_pretrained(model_name)
        model_loader: Any = AutoModelForCausalLM
        self._model = model_loader.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
        )
        self._model.to("cpu")
        self._model.eval()

    def answer(self, question: str, context: str) -> str:
        """Generate one concise answer grounded in the supplied context."""
        messages = [
            {
                "role": "system",
                "content": (
                    "Answer questions using only the supplied context. "
                    "Be concise and do not repeat the prompt or answer."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            },
        ]
        try:
            prompt = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        inputs = self._tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=4096,
        )
        with self._torch.no_grad():
            output = self._model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
                repetition_penalty=1.05,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        generated = output[0][inputs["input_ids"].shape[1]:]
        answer = self._tokenizer.decode(
            generated,
            skip_special_tokens=True,
        )
        return answer.strip() if isinstance(answer, str) else answer[0].strip()


def load_context(
    index_path: str,
    sources: list[MinimalSource],
) -> str:
    """Load chunk text corresponding to retrieved source locations."""
    with Path(index_path).open("rb") as file:
        data = pickle.load(file)
    chunks = data["chunks"]
    context_parts = [
        chunk.text
        for chunk in chunks
        if any(
            chunk.file_path == source.file_path
            and chunk.first == source.first_character_index
            and chunk.last == source.last_character_index
            for source in sources
        )
    ]
    return "\n\n--- SOURCE ---\n\n".join(context_parts)
