"""
Calc-AI — Interactive GUI (Gradio)

The main entry point for the project. Provides a complete UI for:
- Data generation
- Model training
- Evaluation
- Pure neural inference (the AI Calculator)

Run with:
    python app.py
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import matplotlib.pyplot as plt
import pandas as pd
import torch

# Project imports
from calc_ai.data_generator import (
    generate_dataset,
    problems_to_dataframe,
    save_dataset,
    load_dataset,
    create_train_val_test_splits,
)
from calc_ai.model import create_arithmetic_model, get_device
from calc_ai.tokenizer import get_default_tokenizer
from calc_ai.trainer import TrainingConfig, train, ArithmeticDataset
from calc_ai.inference import ArithmeticInference, get_inference_engine
from calc_ai.evaluator import evaluate_model


# =============================================================================
# Global / Session State
# =============================================================================
STATE: Dict[str, Any] = {
    "model": None,
    "tokenizer": None,
    "inference": None,
    "train_data": None,
    "val_data": None,
    "test_data": None,
    "current_checkpoint": None,
    "training_history": [],
}

DATA_DIR = Path("data")
RUNS_DIR = Path("runs")
CHECKPOINTS_DIR = Path("checkpoints")
EXAMPLES_DIR = Path("examples")

DATA_DIR.mkdir(exist_ok=True)
RUNS_DIR.mkdir(exist_ok=True)
CHECKPOINTS_DIR.mkdir(exist_ok=True)


def get_status() -> str:
    inf = STATE.get("inference")
    if inf is None:
        return "⚠️ No model loaded (random weights — train or load a checkpoint)"
    ckpt = STATE.get("current_checkpoint", "in-memory")
    return f"✅ Model ready — {ckpt}"


# =============================================================================
# Helper Functions
# =============================================================================
def _ensure_inference():
    if STATE["inference"] is None:
        STATE["inference"] = get_inference_engine()
    return STATE["inference"]


def load_demo_model() -> str:
    """Try to load a demo/pretrained model if one exists."""
    candidates = [
        EXAMPLES_DIR / "demo_model",
        CHECKPOINTS_DIR / "demo",
        "examples/demo_model",
    ]
    for c in candidates:
        if Path(c).exists():
            try:
                STATE["inference"] = ArithmeticInference.from_checkpoint(str(c))
                STATE["current_checkpoint"] = str(c)
                return f"✅ Loaded demo model from {c}"
            except Exception as e:
                return f"Failed to load {c}: {e}"
    # Fallback to random tiny model
    STATE["inference"] = get_inference_engine(None)
    return "⚠️ No demo checkpoint found — loaded fresh random tiny model (will output garbage until trained)"


def generate_data_ui(
    n_samples: int,
    max_digits: int,
    ops: List[str],
    seed: int,
) -> Tuple[str, pd.DataFrame, str]:
    """Generate synthetic data and update global state."""
    operations = [o for o in ops if o in ["+", "-", "*"]]
    if not operations:
        operations = ["+", "-"]

    problems = generate_dataset(
        n_samples=n_samples,
        max_digits=max_digits,
        operations=operations,
        seed=seed,
    )
    df = problems_to_dataframe(problems)

    # Store in state (as list of dicts for trainer compatibility)
    STATE["train_data"] = [p.to_dict() for p in problems[: int(n_samples * 0.85)]]
    STATE["val_data"] = [p.to_dict() for p in problems[int(n_samples * 0.85) : int(n_samples * 0.95)]]
    STATE["test_data"] = [p.to_dict() for p in problems[int(n_samples * 0.95) : ]]

    # Also save to disk
    save_dataset(problems, DATA_DIR / f"generated_{int(time.time())}.jsonl")

    status = f"Generated {len(problems)} problems | +: {len([p for p in problems if p.op=='+'])} | -: {len([p for p in problems if p.op=='-'])}"
    return status, df.head(12), f"Train: {len(STATE['train_data'])} | Val: {len(STATE.get('val_data', []))} | Test: {len(STATE.get('test_data', []))}"


def quick_generate_small_dataset() -> str:
    """One-click helper for new users."""
    problems = generate_dataset(8000, max_digits=2, seed=123)
    STATE["train_data"] = [p.to_dict() for p in problems[:6800]]
    STATE["val_data"] = [p.to_dict() for p in problems[6800:7600]]
    STATE["test_data"] = [p.to_dict() for p in problems[7600:]]
    return "✅ Quick 8k dataset ready (2-digit + and -). Go to Training Lab!"


def start_training_ui(
    preset: str,
    epochs: int,
    batch_size: int,
    lr: float,
    progress=gr.Progress(track_tqdm=True),
) -> Tuple[str, Any, str]:
    """Launch training from the GUI."""
    if not STATE.get("train_data"):
        return "❌ No training data. Generate data first in Data Lab tab.", None, ""

    cfg = TrainingConfig(
        model_preset=preset,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        output_dir=str(RUNS_DIR),
    )

    history_records = []

    def cb(step_info: Dict):
        history_records.append(step_info)
        progress(0.3 + (step_info.get("step", 0) % 500) / 2000)

    model, tok, hist, ckpt_dir = train(
        train_problems=STATE["train_data"],
        val_problems=STATE.get("val_data"),
        config=cfg,
        tokenizer=get_default_tokenizer(),
        progress_callback=cb,
    )

    STATE["model"] = model
    STATE["tokenizer"] = tok
    STATE["inference"] = ArithmeticInference(model, tok)
    STATE["current_checkpoint"] = str(ckpt_dir)
    STATE["training_history"] = history_records

    # Save a copy into checkpoints for easy loading later
    final_ckpt = CHECKPOINTS_DIR / f"trained_{int(time.time())}"
    try:
        model.save_pretrained(final_ckpt)
    except Exception:
        pass

    # Create simple loss plot
    fig, ax = plt.subplots(figsize=(8, 4))
    if hist.train_losses:
        ax.plot(hist.train_losses, label="Train Loss")
    if hist.val_losses:
        ax.plot([x * (len(hist.train_losses) / max(1, len(hist.val_losses))) for x in range(len(hist.val_losses))],
                hist.val_losses, label="Val Loss", linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    status = f"✅ Training finished. Model saved to {ckpt_dir}"
    return status, fig, str(ckpt_dir)


def run_inference_ui(
    question: str,
    temperature: float,
    max_new: int,
    use_beam: bool,
) -> Tuple[str, str, str]:
    """Run the AI calculator (pure neural inference)."""
    if not question.strip():
        return "", "Please enter an expression like '47 + 128'", get_status()

    infer = _ensure_inference()

    do_sample = temperature > 0.05
    ans, raw = infer.predict(
        question,
        max_new_tokens=max_new,
        temperature=temperature,
        do_sample=do_sample,
        num_beams=3 if use_beam else 1,
    )

    # Safety: never show Python result as the answer
    status = get_status()
    return ans, f"Model output (raw): {raw}", status


def run_evaluation_ui(max_samples: int) -> Tuple[str, pd.DataFrame, str]:
    """Evaluate current model on the test split."""
    if not STATE.get("test_data"):
        return "No test data loaded. Generate data first.", pd.DataFrame(), ""

    infer = _ensure_inference()
    res = evaluate_model(
        inference_engine=infer,
        test_problems=STATE["test_data"],
        max_samples=max_samples or None,
    )

    summary = res["summary"]
    report = (
        f"**Accuracy (relaxed)**: {summary['accuracy']*100:.2f}%\n\n"
        f"**Exact match**: {summary['exact_match_accuracy']*100:.2f}%\n\n"
        f"Total evaluated: {summary['total']}"
    )

    df = pd.DataFrame(res["results"])
    # Show a few columns nicely
    if not df.empty:
        df = df[["question", "ground_truth", "model_answer", "correct"]].copy()

    return report, df.head(30), f"Hardest failures: {len(res.get('hardest_examples', []))}"


def load_checkpoint_ui(path: str) -> str:
    """Load a specific checkpoint into the inference engine."""
    try:
        STATE["inference"] = ArithmeticInference.from_checkpoint(path)
        STATE["current_checkpoint"] = path
        return f"✅ Successfully loaded model from {path}"
    except Exception as e:
        return f"❌ Failed to load: {e}"


# =============================================================================
# Gradio UI
# =============================================================================
def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Calc-AI", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # 🧮 Calc-AI
            **A neural network that learns to do arithmetic — no `eval()`, no calculators.**

            Every answer below is produced token-by-token by a small Transformer trained on synthetic data.
            """
        )

        with gr.Row():
            status_box = gr.Textbox(value=get_status, label="Model Status", interactive=False, scale=3)
            gr.Button("🔄 Reload Demo / Random Model", scale=1).click(load_demo_model, outputs=status_box)

        gr.Markdown("---")

        with gr.Tabs():
            # --------------------------- DASHBOARD ---------------------------
            with gr.TabItem("Dashboard", id="dashboard"):
                gr.Markdown("### Quick AI Calculator (live)")
                with gr.Row():
                    q_in = gr.Textbox(label="Expression", placeholder="47 + 128  or  300 - 147", scale=3)
                    quick_btn = gr.Button("Ask the AI →", variant="primary", scale=1)

                with gr.Row():
                    quick_answer = gr.Textbox(label="AI Answer (neural network only)", scale=2)
                    quick_raw = gr.Textbox(label="Raw model generation", scale=3)

                gr.Examples(
                    examples=["23 + 45", "100 - 37", "19 + 84", "250 - 113", "7 + 7"],
                    inputs=q_in,
                )

                quick_btn.click(
                    run_inference_ui,
                    inputs=[q_in, gr.Slider(0.1, 1.2, 0.7), gr.Slider(4, 16, 8), gr.Checkbox(False)],
                    outputs=[quick_answer, quick_raw, status_box],
                )

                gr.Markdown(
                    """
                    **How to use the full pipeline:**
                    1. Go to **Data Lab** → Generate training data
                    2. Go to **Training Lab** → Train a tiny or small model
                    3. Come back here or use the **AI Calculator** tab for serious inference
                    """
                )

            # --------------------------- DATA LAB ---------------------------
            with gr.TabItem("Data Lab"):
                gr.Markdown("### Synthetic Data Generator")
                with gr.Row():
                    n_samples = gr.Slider(1000, 100000, 20000, step=1000, label="# Examples")
                    max_d = gr.Slider(1, 5, 2, step=1, label="Max Digits per number")
                    seed = gr.Number(42, label="Random Seed", precision=0)

                ops = gr.CheckboxGroup(["+", "-"], value=["+", "-"], label="Operations")

                gen_btn = gr.Button("Generate Dataset", variant="primary")
                quick_gen_btn = gr.Button("⚡ Quick 8k (2-digit) Dataset")

                gen_status = gr.Textbox(label="Generation Status")
                data_preview = gr.DataFrame(label="Sample Problems (first 12)")
                split_info = gr.Textbox(label="Current Splits in Memory")

                gen_btn.click(
                    generate_data_ui,
                    inputs=[n_samples, max_d, ops, seed],
                    outputs=[gen_status, data_preview, split_info],
                )
                quick_gen_btn.click(quick_generate_small_dataset, outputs=gen_status)

                gr.Markdown(
                    "> Data is generated with **true arithmetic** only for labels. "
                    "The model never sees this code at inference time."
                )

            # --------------------------- TRAINING LAB ---------------------------
            with gr.TabItem("Training Lab"):
                gr.Markdown("### Train Your Arithmetic Model")
                with gr.Row():
                    preset = gr.Radio(["tiny", "small"], value="tiny", label="Model Size Preset")
                    epochs = gr.Slider(1, 12, 4, step=1, label="Epochs")
                    batch = gr.Slider(16, 128, 64, step=16, label="Batch Size")
                    lr = gr.Slider(1e-5, 1e-3, 3e-4, step=1e-5, label="Learning Rate", scale=2)

                train_btn = gr.Button("🚀 Start Training", variant="primary", size="lg")
                train_status = gr.Textbox(label="Training Status")
                loss_plot = gr.Plot(label="Training Curves")
                final_ckpt = gr.Textbox(label="Final Checkpoint Path")

                train_btn.click(
                    start_training_ui,
                    inputs=[preset, epochs, batch, lr],
                    outputs=[train_status, loss_plot, final_ckpt],
                )

                gr.Markdown(
                    """
                    **Tips**
                    - "tiny" trains very fast and is enough to learn 1-2 digit arithmetic surprisingly well.
                    - After training finishes, the model is automatically loaded into the AI Calculator.
                    - Check the `runs/` folder for detailed logs and checkpoints.
                    """
                )

            # --------------------------- EVALUATION LAB ---------------------------
            with gr.TabItem("Evaluation Lab"):
                gr.Markdown("### Evaluate Model on Unseen Problems")
                with gr.Row():
                    max_eval = gr.Slider(100, 5000, 500, label="Max Test Samples")
                    eval_btn = gr.Button("Run Evaluation", variant="primary")

                eval_report = gr.Markdown()
                eval_table = gr.DataFrame(label="Sample Predictions (model vs ground truth)")
                eval_extra = gr.Textbox()

                eval_btn.click(
                    run_evaluation_ui,
                    inputs=[max_eval],
                    outputs=[eval_report, eval_table, eval_extra],
                )

            # --------------------------- AI CALCULATOR (FULL) ---------------------------
            with gr.TabItem("AI Calculator", id="calculator"):
                gr.Markdown("## The AI Calculator — Pure Neural Answers Only")

                with gr.Row():
                    calc_q = gr.Textbox(
                        label="Enter arithmetic expression",
                        placeholder="e.g.  142 + 87   or   300 - 159",
                        scale=4,
                    )
                    calc_btn = gr.Button("Calculate with AI", variant="primary", scale=1)

                with gr.Row():
                    calc_answer = gr.Textbox(label="🧠 Neural Network Answer", scale=2)
                    calc_raw = gr.Textbox(label="Raw generation trace", scale=3)

                with gr.Accordion("Generation Settings", open=False):
                    temp = gr.Slider(0.0, 1.5, 0.6, label="Temperature (0 = greedy)")
                    max_new = gr.Slider(4, 20, 10, label="Max new tokens")
                    beam = gr.Checkbox(False, label="Use beam search (slower, sometimes better)")

                gr.Examples(
                    examples=[
                        ["19 + 84"],
                        ["250 - 113"],
                        ["47 + 128"],
                        ["999 - 642"],
                        ["12 + 34"],
                    ],
                    inputs=calc_q,
                )

                calc_btn.click(
                    run_inference_ui,
                    inputs=[calc_q, temp, max_new, beam],
                    outputs=[calc_answer, calc_raw, status_box],
                )

                gr.Markdown(
                    """
                    **Important**: The text you see above was generated **entirely by the neural network**.
                    There is no Python `eval`, no `int(a) + int(b)`, and no external calculator involved.
                    """
                )

            # --------------------------- MODEL LOADER ---------------------------
            with gr.TabItem("Model Manager"):
                gr.Markdown("### Load Previously Trained Models")
                ckpt_path = gr.Textbox(
                    label="Path to checkpoint folder",
                    placeholder="runs/run_172.../final   or   checkpoints/my_model",
                )
                load_btn = gr.Button("Load Checkpoint")
                load_result = gr.Textbox()

                load_btn.click(load_checkpoint_ui, inputs=ckpt_path, outputs=load_result)

                gr.Markdown(
                    """
                    Common locations:
                    - `runs/.../final`
                    - `checkpoints/...`
                    - `examples/demo_model` (if you placed one there)
                    """
                )

        gr.Markdown("---")
        gr.Markdown(
            """
            <small>
            Calc-AI • Educational neural arithmetic project •
            No traditional calculation is performed at inference time.
            </small>
            """
        )

    return demo


# =============================================================================
# Main
# =============================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Calc-AI — Neural Arithmetic GUI")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind to (use 0.0.0.0 to allow other machines)")
    parser.add_argument("--port", type=int, default=7860, help="Port to listen on")
    args = parser.parse_args()

    print("🧮 Starting Calc-AI Gradio interface...")
    print(f"Using device: {get_device()}")

    # Pre-load a random model so the calculator tab works immediately
    STATE["inference"] = get_inference_engine(None)

    ui = build_ui()

    print("\n" + "=" * 60)
    print("Calc-AI is ready!")
    print(f"➜  Local URL:   http://{args.host}:{args.port}")
    if args.host in ("0.0.0.0", "127.0.0.1"):
        print("   → Recommended: http://127.0.0.1:7860   or   http://localhost:7860")
    print("   (Tip: use --host 0.0.0.0 if you want to access from another computer on your network)")
    print("=" * 60 + "\n")

    ui.launch(
        server_name=args.host,
        server_port=args.port,
        share=False,
        show_error=True,
        inbrowser=True,
        quiet=False,
    )