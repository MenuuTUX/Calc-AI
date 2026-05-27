"""
Evaluation pipeline for Calc-AI.

Measures how well the neural network has learned arithmetic on unseen problems.
All answers come from the model — no Python math is used for the "AI" score.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional, Callable

import pandas as pd
import torch
from tqdm.auto import tqdm

from .inference import ArithmeticInference
from .tokenizer import ArithmeticTokenizer


@dataclass
class EvalResult:
    question: str
    ground_truth: str
    model_answer: str
    correct: bool
    exact_match: bool
    numeric_error: Optional[int] = None   # |gt - model| if both parseable

    def to_dict(self):
        return asdict(self)


def evaluate_model(
    inference_engine: ArithmeticInference,
    test_problems: List[dict],
    max_samples: Optional[int] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    gen_kwargs: Optional[dict] = None,
) -> Dict[str, Any]:
    """
    Run full evaluation on a list of test problems.

    Returns rich stats + per-example results.
    """
    if max_samples:
        test_problems = test_problems[:max_samples]

    results: List[EvalResult] = []
    gen_kwargs = gen_kwargs or {"max_new_tokens": 10, "temperature": 0.0, "do_sample": False}

    correct = 0
    exact = 0
    errors = []

    for i, prob in enumerate(tqdm(test_problems, desc="Evaluating")):
        q = prob.get("question") or prob.get("question_str", "").rstrip(" =")
        gt = str(prob.get("answer", ""))

        model_ans, _ = inference_engine.predict(q, **gen_kwargs)

        is_exact = (model_ans.strip() == gt.strip())
        is_correct = is_exact

        # Try numeric error
        num_err = None
        try:
            gt_num = int(gt)
            pred_num = int(model_ans) if model_ans.lstrip("-").isdigit() else None
            if pred_num is not None:
                num_err = abs(gt_num - pred_num)
                if num_err == 0:
                    is_correct = True
        except Exception:
            pass

        if is_exact:
            exact += 1
        if is_correct:
            correct += 1

        res = EvalResult(
            question=q,
            ground_truth=gt,
            model_answer=model_ans,
            correct=is_correct,
            exact_match=is_exact,
            numeric_error=num_err,
        )
        results.append(res)

        if progress_callback:
            progress_callback(i + 1, len(test_problems))

    # Aggregate stats
    total = len(results)
    acc = correct / total if total > 0 else 0
    exact_acc = exact / total if total > 0 else 0

    # Breakdown by operation and answer length (difficulty proxy)
    df = pd.DataFrame([r.to_dict() for r in results])
    if "question" in df.columns:
        df["op"] = df["question"].apply(lambda x: "+" if "+" in x else ("-" if "-" in x else "*"))
        df["ans_len"] = df["ground_truth"].str.len()

    op_breakdown = {}
    if not df.empty and "op" in df.columns:
        for op in df["op"].unique():
            op_df = df[df["op"] == op]
            op_breakdown[op] = {
                "count": len(op_df),
                "accuracy": float(op_df["correct"].mean()),
            }

    # Hardest problems (largest numeric error or wrong)
    hardest = df[~df["correct"]].sort_values("numeric_error", ascending=False).head(10) if "numeric_error" in df else df[~df["correct"]].head(10)

    summary = {
        "total": total,
        "correct": correct,
        "accuracy": round(acc, 4),
        "exact_match_accuracy": round(exact_acc, 4),
        "operation_breakdown": op_breakdown,
        "avg_numeric_error": float(df["numeric_error"].mean()) if "numeric_error" in df and df["numeric_error"].notna().any() else None,
    }

    return {
        "summary": summary,
        "results": [r.to_dict() for r in results],
        "dataframe": df,
        "hardest_examples": hardest.to_dict("records") if not hardest.empty else [],
    }


def print_evaluation_report(eval_dict: Dict[str, Any]):
    """Pretty print a summary of evaluation results."""
    s = eval_dict["summary"]
    print("=" * 50)
    print("CALC-AI EVALUATION REPORT")
    print("=" * 50)
    print(f"Total examples     : {s['total']}")
    print(f"Correct (relaxed)  : {s['correct']} ({s['accuracy']*100:.2f}%)")
    print(f"Exact string match : {s['exact_match_accuracy']*100:.2f}%")
    print()
    print("By operation:")
    for op, stats in s["operation_breakdown"].items():
        print(f"  {op}: {stats['accuracy']*100:.1f}% ({stats['count']} examples)")
    if s["avg_numeric_error"] is not None:
        print(f"\nAverage numeric error: {s['avg_numeric_error']:.2f}")
    print("=" * 50)


if __name__ == "__main__":
    print("Evaluator ready. Use from GUI or CLI after training a model.")