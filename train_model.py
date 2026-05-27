#!/usr/bin/env python3
"""
Simple CLI training script.
"""
import argparse
from calc_ai.data_generator import load_dataset
from calc_ai.trainer import TrainingConfig, train
from calc_ai.tokenizer import get_default_tokenizer

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, help="Path to train.jsonl")
    parser.add_argument("--val", default=None)
    parser.add_argument("--preset", default="tiny", choices=["tiny", "small"])
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()

    train_data = [p.to_dict() if hasattr(p, "to_dict") else p for p in load_dataset(args.train)]
    val_data = load_dataset(args.val) if args.val else None

    cfg = TrainingConfig(
        model_preset=args.preset,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
    )

    model, tok, history, ckpt = train(train_data, val_data, cfg, get_default_tokenizer())
    print(f"\nDone. Model at: {ckpt}")