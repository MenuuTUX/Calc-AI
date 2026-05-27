"""
Calc-AI: An AI-powered calculator that learns arithmetic from data.

No Python eval is used at inference time — every answer comes from a neural network.
"""

__version__ = "0.1.0"

from .data_generator import (
    generate_problem,
    generate_dataset,
    create_train_val_test_splits,
    load_dataset,
    save_dataset,
    problems_to_dataframe,
)
from .tokenizer import ArithmeticTokenizer, get_default_tokenizer
from .model import create_arithmetic_model, get_device
from .inference import ArithmeticInference, get_inference_engine
from .evaluator import evaluate_model

__all__ = [
    "generate_problem",
    "generate_dataset",
    "create_train_val_test_splits",
    "ArithmeticTokenizer",
    "create_arithmetic_model",
    "ArithmeticInference",
    "get_inference_engine",
    "evaluate_model",
]