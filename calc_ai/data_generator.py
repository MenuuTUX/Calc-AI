"""
Data Generator for Calc-AI.

Creates synthetic arithmetic problems (a op b) with correct answers.
This is the ONLY place where actual arithmetic is performed — to create
ground-truth labels for training. Inference never uses this logic.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Literal, Optional

import pandas as pd


Operation = Literal["+", "-", "*"]


@dataclass
class ArithmeticProblem:
    id: int
    a: int
    b: int
    op: Operation
    question: str          # e.g. "47 + 128"
    answer: str            # e.g. "175"  (as string for tokenization)
    question_str: str      # e.g. "47 + 128 = "
    full_str: str          # e.g. "47 + 128 = 175"

    def to_dict(self) -> dict:
        return asdict(self)


def _compute_answer(a: int, b: int, op: Operation) -> int:
    """Compute ground truth. Only used during data generation."""
    if op == "+":
        return a + b
    elif op == "-":
        return a - b
    elif op == "*":
        return a * b
    raise ValueError(f"Unsupported operation: {op}")


def generate_problem(
    max_digits: int = 3,
    min_digits: int = 1,
    operations: Optional[list[Operation]] = None,
    problem_id: int = 0,
    allow_negative: bool = True,
) -> ArithmeticProblem:
    """
    Generate a single arithmetic problem.

    Args:
        max_digits: Maximum number of digits for each operand.
        min_digits: Minimum number of digits.
        operations: List of allowed operations. Defaults to ["+", "-"].
        problem_id: Unique identifier for this problem.
        allow_negative: Whether negative results are allowed (for subtraction).
    """
    if operations is None:
        operations = ["+", "-"]

    op = random.choice(operations)

    # Generate operands with controlled digit length
    digits_a = random.randint(min_digits, max_digits)
    digits_b = random.randint(min_digits, max_digits)

    # For subtraction, sometimes ensure a >= b so result is non-negative
    if op == "-" and not allow_negative:
        a = random.randint(10 ** (digits_a - 1), 10 ** digits_a - 1)
        b = random.randint(10 ** (digits_b - 1), min(a, 10 ** digits_b - 1))
    else:
        a = random.randint(10 ** (digits_a - 1), 10 ** digits_a - 1)
        b = random.randint(10 ** (digits_b - 1), 10 ** digits_b - 1)

    # Occasionally swap for subtraction to get negative results (good for learning)
    if op == "-" and allow_negative and random.random() < 0.3:
        a, b = b, a

    result = _compute_answer(a, b, op)

    question = f"{a} {op} {b}"
    answer = str(result)
    question_str = f"{question} = "
    full_str = f"{question} = {answer}"

    return ArithmeticProblem(
        id=problem_id,
        a=a,
        b=b,
        op=op,
        question=question,
        answer=answer,
        question_str=question_str,
        full_str=full_str,
    )


def generate_dataset(
    n_samples: int,
    max_digits: int = 3,
    min_digits: int = 1,
    operations: Optional[list[Operation]] = None,
    seed: int = 42,
    allow_negative: bool = True,
) -> list[ArithmeticProblem]:
    """Generate a full dataset of unique-ish arithmetic problems."""
    if operations is None:
        operations = ["+", "-"]

    random.seed(seed)

    problems: list[ArithmeticProblem] = []
    seen = set()

    attempts = 0
    max_attempts = n_samples * 10

    while len(problems) < n_samples and attempts < max_attempts:
        attempts += 1
        prob = generate_problem(
            max_digits=max_digits,
            min_digits=min_digits,
            operations=operations,
            problem_id=len(problems),
            allow_negative=allow_negative,
        )
        key = (prob.a, prob.b, prob.op)
        if key not in seen:
            seen.add(key)
            problems.append(prob)

    if len(problems) < n_samples:
        print(f"Warning: Only generated {len(problems)} unique problems "
              f"(requested {n_samples}). Try increasing max_digits or allowing duplicates.")

    return problems


def problems_to_dataframe(problems: list[ArithmeticProblem]) -> pd.DataFrame:
    """Convert list of problems to a pandas DataFrame for GUI / analysis."""
    records = [p.to_dict() for p in problems]
    return pd.DataFrame.from_records(records)


def save_dataset(
    problems: list[ArithmeticProblem],
    path: str | Path,
    format: Literal["jsonl", "csv"] = "jsonl",
) -> Path:
    """Save dataset to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if format == "jsonl":
        with open(path, "w", encoding="utf-8") as f:
            for p in problems:
                f.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")
    elif format == "csv":
        df = problems_to_dataframe(problems)
        df.to_csv(path, index=False)
    else:
        raise ValueError(f"Unsupported format: {format}")

    return path


def load_dataset(path: str | Path) -> list[ArithmeticProblem]:
    """Load a previously saved dataset."""
    path = Path(path)
    problems: list[ArithmeticProblem] = []

    if path.suffix == ".jsonl":
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    problems.append(ArithmeticProblem(**data))
    elif path.suffix == ".csv":
        df = pd.read_csv(path)
        for _, row in df.iterrows():
            problems.append(ArithmeticProblem(**row.to_dict()))
    else:
        raise ValueError(f"Unsupported file type: {path}")

    return problems


def create_train_val_test_splits(
    n_total: int = 50000,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    max_digits: int = 3,
    operations: Optional[list[Operation]] = None,
    base_seed: int = 42,
    output_dir: str | Path = "data",
) -> dict[str, Path]:
    """
    Generate and save train / validation / test splits.

    Test set uses a different seed and slightly shifted distribution
    (more digits on average) to measure generalization.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if operations is None:
        operations = ["+", "-"]

    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    n_test = n_total - n_train - n_val

    print(f"Generating dataset: {n_train} train | {n_val} val | {n_test} test")

    # Train + Val from same distribution
    train_problems = generate_dataset(
        n_samples=n_train,
        max_digits=max_digits,
        operations=operations,
        seed=base_seed,
    )
    val_problems = generate_dataset(
        n_samples=n_val,
        max_digits=max_digits,
        operations=operations,
        seed=base_seed + 1,
    )

    # Test set: slightly harder / different distribution
    test_problems = generate_dataset(
        n_samples=n_test,
        max_digits=min(max_digits + 1, 6),   # allow slightly larger numbers
        min_digits=1,
        operations=operations,
        seed=base_seed + 999,
        allow_negative=True,
    )

    paths = {
        "train": save_dataset(train_problems, output_dir / "train.jsonl"),
        "val": save_dataset(val_problems, output_dir / "val.jsonl"),
        "test": save_dataset(test_problems, output_dir / "test.jsonl"),
    }

    print("Saved splits:")
    for split, p in paths.items():
        print(f"  {split}: {p} ({len(load_dataset(p))} examples)")

    return paths


if __name__ == "__main__":
    # Quick demo when run directly
    print("Generating demo dataset (5k examples, 1-3 digits, + and -)...")
    problems = generate_dataset(5000, max_digits=3, seed=123)
    df = problems_to_dataframe(problems)
    print(df.head(8).to_string(index=False))
    print(f"\nTotal: {len(df)} problems")
    print(f"Operations: {df['op'].value_counts().to_dict()}")
    print(f"Answer length distribution:\n{df['answer'].str.len().value_counts().sort_index()}")