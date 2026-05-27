"""
Training pipeline for Calc-AI.

Custom training loop (easy to understand + integrate with GUI)
with proper loss masking so the model only learns to predict answers.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm

from .model import create_arithmetic_model, get_device, save_model
from .tokenizer import ArithmeticTokenizer, get_default_tokenizer


@dataclass
class TrainingConfig:
    model_preset: str = "tiny"
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 0.01
    epochs: int = 5
    max_length: int = 64
    grad_clip: float = 1.0
    warmup_steps: int = 100
    save_every: int = 1          # epochs
    eval_every: int = 200        # steps
    output_dir: str = "runs"
    device: str | None = None


@dataclass
class TrainingHistory:
    train_losses: List[float] = field(default_factory=list)
    train_accuracies: List[float] = field(default_factory=list)
    val_losses: List[float] = field(default_factory=list)
    val_accuracies: List[float] = field(default_factory=list)
    steps: List[int] = field(default_factory=list)
    epoch_times: List[float] = field(default_factory=list)


class ArithmeticDataset(Dataset):
    """
    Dataset that returns:
      - input_ids
      - labels (with -100 for prompt portion)
      - attention_mask
    """

    def __init__(
        self,
        problems: List[dict] | List[Any],
        tokenizer: ArithmeticTokenizer,
        max_length: int = 64,
        use_full_str: bool = True,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.use_full_str = use_full_str

        # Normalize to list of dicts with 'full_str' and 'question_str'
        self.items: List[dict] = []
        for p in problems:
            if isinstance(p, dict):
                self.items.append(p)
            else:
                # Assume dataclass-like with attributes
                self.items.append({
                    "full_str": getattr(p, "full_str", str(p)),
                    "question_str": getattr(p, "question_str", ""),
                    "answer": getattr(p, "answer", ""),
                })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.items[idx]
        full = item.get("full_str") or item.get("question", "")
        prompt = item.get("question_str", "")

        if not prompt and "=" in full:
            prompt = full.split("=", 1)[0] + " = "

        # Tokenize full sequence
        input_ids = self.tokenizer.encode(full, add_bos=True, add_eos=True)

        # Truncate / pad
        if len(input_ids) > self.max_length:
            input_ids = input_ids[: self.max_length]

        # Create labels: copy of input_ids, mask prompt portion
        labels = input_ids.copy()

        # Find where the answer starts (after the first "=")
        prompt_ids = self.tokenizer.encode(prompt, add_bos=True)
        prompt_len = min(len(prompt_ids), len(labels))

        # Mask everything before the answer
        for i in range(prompt_len):
            labels[i] = -100

        # Also mask padding if we had any (we don't pad here, collator does)
        attention_mask = [1] * len(input_ids)

        # Pad to max_length
        pad_len = self.max_length - len(input_ids)
        if pad_len > 0:
            input_ids += [self.tokenizer.pad_token_id] * pad_len
            labels += [-100] * pad_len
            attention_mask += [0] * pad_len

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """Simple collate that stacks tensors."""
    keys = batch[0].keys()
    return {k: torch.stack([b[k] for b in batch]) for k in keys}


def compute_answer_accuracy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    tokenizer: ArithmeticTokenizer,
) -> float:
    """
    Compute token-level accuracy only on the answer portion (where labels != -100).
    """
    preds = logits.argmax(dim=-1)

    # Only consider positions where we have labels
    mask = labels != -100
    if mask.sum() == 0:
        return 0.0

    correct = (preds[mask] == labels[mask]).float().mean()
    return float(correct.item())


def train(
    train_problems: List[dict],
    val_problems: Optional[List[dict]] = None,
    config: Optional[TrainingConfig] = None,
    tokenizer: Optional[ArithmeticTokenizer] = None,
    progress_callback: Optional[Callable[[Dict], None]] = None,
) -> tuple[torch.nn.Module, ArithmeticTokenizer, TrainingHistory, Path]:
    """
    Main training function.

    Returns:
        (model, tokenizer, history, checkpoint_dir)
    """
    if config is None:
        config = TrainingConfig()
    if tokenizer is None:
        tokenizer = get_default_tokenizer()

    device = torch.device(config.device) if config.device else get_device()
    print(f"Training on device: {device}")

    # Create model
    model = create_arithmetic_model(
        preset=config.model_preset,
        tokenizer=tokenizer,
        max_length=config.max_length,
    )
    model.to(device)

    # Datasets
    train_ds = ArithmeticDataset(train_problems, tokenizer, config.max_length)
    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        drop_last=True,
    )

    val_loader = None
    if val_problems:
        val_ds = ArithmeticDataset(val_problems, tokenizer, config.max_length)
        val_loader = DataLoader(
            val_ds, batch_size=config.batch_size, shuffle=False, collate_fn=collate_fn
        )

    # Optimizer + scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )

    total_steps = len(train_loader) * config.epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: min(
            (step + 1) / max(1, config.warmup_steps),
            1.0,
        ),
    )

    history = TrainingHistory()
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = output_dir / f"run_{int(time.time())}"
    run_dir.mkdir()

    # Save config
    with open(run_dir / "config.json", "w") as f:
        json.dump(config.__dict__, f, indent=2, default=str)

    global_step = 0
    best_val_acc = 0.0

    print(f"Starting training for {config.epochs} epochs "
          f"({len(train_loader)} steps/epoch)...")

    for epoch in range(config.epochs):
        model.train()
        epoch_start = time.time()
        epoch_losses = []
        epoch_accs = []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.epochs}")
        for step, batch in enumerate(pbar):
            batch = {k: v.to(device) for k, v in batch.items()}

            outputs = model(**batch)
            loss = outputs.loss

            loss.backward()

            if config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)

            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            with torch.no_grad():
                acc = compute_answer_accuracy(outputs.logits, batch["labels"], tokenizer)

            epoch_losses.append(float(loss.item()))
            epoch_accs.append(acc)
            global_step += 1

            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "acc": f"{acc:.3f}",
            })

            if global_step % 10 == 0 and progress_callback:
                progress_callback({
                    "step": global_step,
                    "epoch": epoch,
                    "loss": loss.item(),
                    "acc": acc,
                    "lr": scheduler.get_last_lr()[0],
                })

            # Occasional validation
            if val_loader and global_step % config.eval_every == 0:
                val_loss, val_acc = evaluate(model, val_loader, tokenizer, device)
                history.val_losses.append(val_loss)
                history.val_accuracies.append(val_acc)
                print(f"\n[Step {global_step}] Val loss: {val_loss:.4f} | Val acc: {val_acc:.4f}")

                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    save_model(model, run_dir / "best_checkpoint", tokenizer)
                    print(f"  New best validation accuracy: {best_val_acc:.4f} — saved best_checkpoint")

        epoch_time = time.time() - epoch_start
        avg_loss = sum(epoch_losses) / len(epoch_losses)
        avg_acc = sum(epoch_accs) / len(epoch_accs)

        history.train_losses.append(avg_loss)
        history.train_accuracies.append(avg_acc)
        history.steps.append(global_step)
        history.epoch_times.append(epoch_time)

        print(f"Epoch {epoch+1} done in {epoch_time:.1f}s | "
              f"train_loss={avg_loss:.4f} train_acc={avg_acc:.4f}")

        # Save checkpoint
        if (epoch + 1) % config.save_every == 0:
            ckpt_dir = run_dir / f"epoch_{epoch+1}"
            save_model(model, ckpt_dir, tokenizer)
            print(f"Saved checkpoint to {ckpt_dir}")

    # Final save
    final_dir = run_dir / "final"
    save_model(model, final_dir, tokenizer)
    print(f"\nTraining complete. Final model saved to {final_dir}")

    # Save history
    with open(run_dir / "history.json", "w") as f:
        json.dump({
            "train_losses": history.train_losses,
            "train_accuracies": history.train_accuracies,
            "val_losses": history.val_losses,
            "val_accuracies": history.val_accuracies,
            "steps": history.steps,
        }, f, indent=2)

    return model, tokenizer, history, final_dir


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    dataloader: DataLoader,
    tokenizer: ArithmeticTokenizer,
    device: torch.device,
) -> tuple[float, float]:
    """Run evaluation and return (avg_loss, avg_accuracy)."""
    model.eval()
    losses = []
    accs = []

    for batch in dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        losses.append(outputs.loss.item())

        acc = compute_answer_accuracy(outputs.logits, batch["labels"], tokenizer)
        accs.append(acc)

    model.train()
    return sum(losses) / len(losses), sum(accs) / len(accs) if accs else 0.0


if __name__ == "__main__":
    # Minimal demo (requires data)
    print("Trainer module loaded. Use via GUI or training script for real runs.")