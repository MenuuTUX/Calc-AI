"""
Pure neural inference for Calc-AI.

This module contains the ONLY code path that produces answers for users.
It is deliberately isolated from any arithmetic logic.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from transformers import GPT2LMHeadModel

from .model import load_arithmetic_model, get_device
from .tokenizer import ArithmeticTokenizer, get_default_tokenizer


class ArithmeticInference:
    """
    High-level inference wrapper.

    Usage:
        infer = ArithmeticInference.from_checkpoint("checkpoints/my_model")
        answer, raw = infer.predict("47 + 128")
        print(answer)   # "175"  (or whatever the model said)
    """

    def __init__(
        self,
        model: GPT2LMHeadModel,
        tokenizer: ArithmeticTokenizer,
        device: Optional[torch.device] = None,
        max_length: int = 32,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or get_device()
        self.model.to(self.device)
        self.model.eval()
        self.max_length = max_length

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        device: Optional[str | torch.device] = None,
    ) -> "ArithmeticInference":
        """Load model and tokenizer from a saved directory."""
        dev = torch.device(device) if isinstance(device, str) else (device or get_device())
        model, tokenizer = load_arithmetic_model(checkpoint_path, device=dev)
        return cls(model, tokenizer, device=dev)

    def _format_prompt(self, question: str) -> str:
        """Normalize user input into the exact format the model was trained on."""
        q = question.strip()
        # Accept "47+128", "47 + 128", "47+ 128" etc.
        q = q.replace(" ", "")
        # Insert spaces around operator if missing
        for op in "+-*":
            q = q.replace(op, f" {op} ")
        q = q.strip()
        return f"{q} = "

    @torch.no_grad()
    def predict(
        self,
        question: str,
        max_new_tokens: int = 12,
        temperature: float = 0.7,
        top_k: int = 5,
        do_sample: bool = True,
        num_beams: int = 1,
    ) -> Tuple[str, str]:
        """
        Run pure neural inference.

        Returns:
            (clean_answer, raw_generated_text)
        """
        prompt = self._format_prompt(question)
        input_ids = torch.tensor(
            [self.tokenizer.encode(prompt, add_bos=True)],
            device=self.device
        )

        # Generate — carefully handle greedy vs sampling for transformers >=4.40
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = max(0.01, temperature)
            if top_k and top_k > 0:
                gen_kwargs["top_k"] = top_k
        else:
            gen_kwargs["num_beams"] = max(1, num_beams)

        output_ids = self.model.generate(input_ids, **gen_kwargs)

        # Decode full generation
        generated = self.tokenizer.decode(output_ids[0].tolist())

        # Extract everything after the prompt
        answer_part = generated[len(prompt):].strip()

        # Clean common artifacts
        answer_part = answer_part.split(self.tokenizer.eos_token)[0].strip()
        answer_part = answer_part.split("\n")[0].strip()

        # Keep only digits and minus sign (model sometimes hallucinates)
        clean = "".join(ch for ch in answer_part if ch in "-0123456789").strip()

        if not clean:
            clean = answer_part[:8]  # fallback

        return clean, generated

    def batch_predict(self, questions: list[str], **gen_kwargs) -> list[tuple[str, str]]:
        return [self.predict(q, **gen_kwargs) for q in questions]


# Convenience singleton-style loader for the GUI
_loaded_infer: ArithmeticInference | None = None


def get_inference_engine(checkpoint: Optional[str] = None) -> ArithmeticInference:
    """
    Get (or lazily create) an inference engine.

    If checkpoint is None, tries to load a demo model from examples/ or creates
    an untrained tiny model (useful for testing the GUI before training).
    """
    global _loaded_infer

    if checkpoint is None:
        # Try common locations (now with better error reporting)
        candidates = [
            "examples/demo_model",
            "checkpoints/demo",
            "checkpoints/latest",
        ]
        for c in candidates:
            try:
                _loaded_infer = ArithmeticInference.from_checkpoint(c)
                print(f"✅ Loaded trained model from {c}")
                return _loaded_infer
            except Exception as e:
                print(f"[Inference] Could not load from {c}: {e}")
                continue

        # Fallback: untrained model
        print("⚠️  No trained model found — loading fresh tiny model (random weights).")
        print("   Tip: Run './start.sh --quick' or train in the GUI to get a working model.")
        from .model import create_arithmetic_model
        tok = get_default_tokenizer()
        model = create_arithmetic_model("tiny", tokenizer=tok)
        _loaded_infer = ArithmeticInference(model, tok)
        return _loaded_infer

    _loaded_infer = ArithmeticInference.from_checkpoint(checkpoint)
    return _loaded_infer


if __name__ == "__main__":
    print("Inference module ready.")
    print("Example usage (after you train a model):")
    print("  infer = ArithmeticInference.from_checkpoint('runs/.../final')")
    print("  ans, raw = infer.predict('23 + 45')")