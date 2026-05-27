"""
Model definition for Calc-AI.

Uses a small decoder-only Transformer (GPT-2 architecture) from the
Hugging Face transformers library with a drastically reduced config.

This model learns to predict arithmetic answers purely from patterns in data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedModel

from .tokenizer import ArithmeticTokenizer, get_default_tokenizer


@dataclass
class ModelConfig:
    """Configuration for the arithmetic model."""
    preset: str = "tiny"           # "tiny" | "small"
    vocab_size: int = 32           # Will be overridden by tokenizer
    max_length: int = 128
    n_embd: int = 256
    n_layer: int = 4
    n_head: int = 4
    n_positions: int = 256
    dropout: float = 0.1


PRESETS = {
    "tiny": {
        "n_embd": 192,
        "n_layer": 3,
        "n_head": 3,
        "n_positions": 128,
        "dropout": 0.05,
    },
    "small": {
        "n_embd": 384,
        "n_layer": 6,
        "n_head": 6,
        "n_positions": 256,
        "dropout": 0.1,
    },
}


def create_arithmetic_model(
    preset: str = "tiny",
    tokenizer: Optional[ArithmeticTokenizer] = None,
    max_length: int = 128,
) -> GPT2LMHeadModel:
    """
    Create a small GPT-2 style model suitable for learning arithmetic.

    The model is deliberately tiny so it can be trained on a laptop
    (especially Apple Silicon with MPS) in reasonable time.
    """
    if tokenizer is None:
        tokenizer = get_default_tokenizer()

    if preset not in PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Choose from {list(PRESETS)}")

    cfg = PRESETS[preset].copy()
    config = GPT2Config(
        vocab_size=tokenizer.vocab_size,
        n_positions=cfg["n_positions"],
        n_embd=cfg["n_embd"],
        n_layer=cfg["n_layer"],
        n_head=cfg["n_head"],
        n_inner=cfg["n_embd"] * 4,
        activation_function="gelu_new",
        resid_pdrop=cfg["dropout"],
        embd_pdrop=cfg["dropout"],
        attn_pdrop=cfg["dropout"],
        layer_norm_epsilon=1e-5,
        initializer_range=0.02,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

    model = GPT2LMHeadModel(config)

    # Report size
    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Created '{preset}' arithmetic model: {total_params / 1e6:.2f}M parameters "
          f"({trainable / 1e6:.2f}M trainable)")

    return model


def save_model(model: PreTrainedModel, path: str, tokenizer: ArithmeticTokenizer):
    """Save model + tokenizer in a HuggingFace-compatible way."""
    from pathlib import Path
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(path)
    # Also save our custom tokenizer state
    import json
    with open(path / "arithmetic_tokenizer.json", "w") as f:
        json.dump({
            "vocab": tokenizer.vocab,
            "pad_token": tokenizer.pad_token,
            "eos_token": tokenizer.eos_token,
        }, f, indent=2)
    print(f"Model + tokenizer saved to {path}")


def load_arithmetic_model(path: str, device: str | torch.device = "cpu") -> tuple[GPT2LMHeadModel, ArithmeticTokenizer]:
    """Load a previously saved arithmetic model.
    
    This expects the checkpoint to contain both the HF model files
    AND our arithmetic_tokenizer.json (saved via save_model() in trainer).
    """
    from pathlib import Path
    path = Path(path).expanduser().resolve()

    if not path.exists():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {path}")

    config_file = path / "config.json"
    if not config_file.exists():
        raise FileNotFoundError(
            f"Checkpoint at {path} does not look like a valid Hugging Face model "
            f"(missing config.json). Point to a 'final' or 'epoch_X' folder inside a run."
        )

    print(f"[Model Loader] Loading from: {path}")

    model = GPT2LMHeadModel.from_pretrained(path)
    model.to(device)
    model.eval()

    # Load custom tokenizer if present (preferred)
    import json
    tok_path = path / "arithmetic_tokenizer.json"
    if tok_path.exists():
        with open(tok_path) as f:
            data = json.load(f)
        print(f"[Model Loader] Found custom arithmetic_tokenizer.json")
        tokenizer = ArithmeticTokenizer()
        tokenizer.vocab = data["vocab"]
        tokenizer.token_to_id = {t: i for i, t in enumerate(tokenizer.vocab)}
        tokenizer.id_to_token = {i: t for t, i in tokenizer.token_to_id.items()}
        tokenizer.pad_token_id = tokenizer.token_to_id[data["pad_token"]]
        tokenizer.eos_token_id = tokenizer.token_to_id[data["eos_token"]]
        tokenizer.vocab_size = len(tokenizer.vocab)
    else:
        print(f"[Model Loader] No arithmetic_tokenizer.json found — using default tokenizer")
        tokenizer = get_default_tokenizer()

    return model, tokenizer


def get_device() -> torch.device:
    """Select the best available device (MPS > CUDA > CPU)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


if __name__ == "__main__":
    print("Creating tiny model for demo...")
    tok = get_default_tokenizer()
    model = create_arithmetic_model("tiny", tokenizer=tok)

    # Quick forward test
    example = "47 + 128 = "
    ids = torch.tensor([tok.encode(example)])
    with torch.no_grad():
        out = model(input_ids=ids)
    print("Forward pass successful. Logits shape:", out.logits.shape)
    print("Device would be:", get_device())