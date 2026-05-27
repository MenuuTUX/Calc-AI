#!/usr/bin/env python3
"""
CLI helper to generate arithmetic datasets.
"""
from calc_ai.data_generator import create_train_val_test_splits
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50000, help="Total examples")
    parser.add_argument("--digits", type=int, default=3)
    parser.add_argument("--out", default="data")
    args = parser.parse_args()

    create_train_val_test_splits(
        n_total=args.n,
        max_digits=args.digits,
        output_dir=args.out,
    )