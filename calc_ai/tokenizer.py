"""
ArithmeticTokenizer — A tiny character-level tokenizer for arithmetic expressions.

Designed specifically for the Calc-AI project. Very small vocabulary forces
the model to learn the actual algorithm instead of relying on tokenization tricks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Union


SPECIAL_TOKENS = ["[PAD]", "[EOS]", "[UNK]", "[BOS]"]
CHARS = list("0123456789+-* =")   # space and '=' are important


@dataclass
class ArithmeticTokenizer:
    """
    Character-level tokenizer for arithmetic.

    Example:
        >>> tok = ArithmeticTokenizer()
        >>> ids = tok.encode("47 + 128 = ")
        >>> tok.decode(ids)
        '47 + 128 = '
    """

    pad_token: str = "[PAD]"
    eos_token: str = "[EOS]"
    unk_token: str = "[UNK]"
    bos_token: str = "[BOS]"

    def __post_init__(self):
        self.vocab = SPECIAL_TOKENS + CHARS
        self.token_to_id = {t: i for i, t in enumerate(self.vocab)}
        self.id_to_token = {i: t for t, i in self.token_to_id.items()}

        self.pad_token_id = self.token_to_id[self.pad_token]
        self.eos_token_id = self.token_to_id[self.eos_token]
        self.unk_token_id = self.token_to_id[self.unk_token]
        self.bos_token_id = self.token_to_id[self.bos_token]

        self.vocab_size = len(self.vocab)

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[int]:
        """Encode string to list of token ids."""
        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_token_id)

        for ch in text:
            if ch in self.token_to_id:
                ids.append(self.token_to_id[ch])
            else:
                ids.append(self.unk_token_id)

        if add_eos:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, ids: Union[List[int], Sequence[int]]) -> str:
        """Decode list of ids back to string (ignores special tokens except space)."""
        tokens = []
        for i in ids:
            tok = self.id_to_token.get(i, self.unk_token)
            if tok in SPECIAL_TOKENS:
                if tok == "[PAD]":
                    continue
                # For EOS/BOS we usually don't want them rendered
                continue
            tokens.append(tok)
        return "".join(tokens)

    def batch_encode(
        self,
        texts: List[str],
        add_bos: bool = False,
        add_eos: bool = False,
        padding: bool = True,
        max_length: int | None = None,
    ) -> dict:
        """
        Batch encode with optional padding.

        Returns:
            {
                "input_ids": List[List[int]],
                "attention_mask": List[List[int]]
            }
        """
        encoded = [
            self.encode(t, add_bos=add_bos, add_eos=add_eos) for t in texts
        ]

        if max_length is not None:
            encoded = [seq[:max_length] for seq in encoded]

        if not padding:
            return {"input_ids": encoded}

        # Pad to max length in batch
        batch_max = max(len(seq) for seq in encoded)
        input_ids = []
        attention_mask = []

        for seq in encoded:
            pad_len = batch_max - len(seq)
            input_ids.append(seq + [self.pad_token_id] * pad_len)
            attention_mask.append([1] * len(seq) + [0] * pad_len)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

    def __call__(self, text: Union[str, List[str]], **kwargs):
        if isinstance(text, str):
            return self.encode(text, **kwargs)
        return self.batch_encode(text, **kwargs)

    def get_vocab(self) -> dict:
        return self.token_to_id.copy()

    def __len__(self) -> int:
        return self.vocab_size


# Singleton for convenience
_default_tokenizer: ArithmeticTokenizer | None = None


def get_default_tokenizer() -> ArithmeticTokenizer:
    """Get (or create) the shared default ArithmeticTokenizer instance."""
    global _default_tokenizer
    if _default_tokenizer is None:
        _default_tokenizer = ArithmeticTokenizer()
    return _default_tokenizer


if __name__ == "__main__":
    tok = ArithmeticTokenizer()
    print("Vocab size:", len(tok))
    print("Vocab:", tok.vocab)

    example = "47 + 128 = 175"
    ids = tok.encode(example, add_bos=True, add_eos=True)
    print("Example:", example)
    print("IDs:", ids)
    print("Decoded:", tok.decode(ids))

    batch = tok.batch_encode(["12 + 3 = ", "100 - 7 = 93"], padding=True)
    print("\nBatch input_ids:")
    for row in batch["input_ids"]:
        print(row, "->", tok.decode(row))