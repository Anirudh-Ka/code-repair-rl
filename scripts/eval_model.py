"""Evaluate a base model, or a base model plus a trained adapter, on one split.

    python scripts/eval_model.py --tasks data/processed/test.jsonl --out runs/base_test.json
    python scripts/eval_model.py --tasks data/processed/test.jsonl --adapter runs/grpo/best \
        --out runs/grpo_test.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from repair_rl.modeling import evaluate_policy, load_policy  # noqa: E402
from repair_rl.tasks import read_tasks  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    p.add_argument("--adapter", default=None)
    p.add_argument("--tasks", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    tasks = read_tasks(args.tasks)
    if args.limit:
        tasks = tasks[: args.limit]
    model, tok = load_policy(args.model, adapter=args.adapter, dtype=args.dtype)
    metrics, outcomes, texts = evaluate_policy(
        model, tok, tasks, batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens, workers=args.workers,
    )

    # Solve rate per bug type: where the model is strong and where it is not.
    by_operator: dict[str, list[bool]] = defaultdict(list)
    for task, outcome in zip(tasks, outcomes):
        by_operator[task.mutation.split(":")[0]].append(outcome.solved)
    metrics["solve_rate_by_operator"] = {
        op: {"n": len(v), "solve_rate": sum(v) / len(v)} for op, v in sorted(by_operator.items())
    }

    report = {
        "model": args.model,
        "adapter": args.adapter,
        "tasks": str(args.tasks),
        "metrics": metrics,
        "episodes": [
            {
                "task_id": task.task_id,
                "mutation": task.mutation,
                "solved": outcome.solved,
                "reward": outcome.reward,
                "unchanged": outcome.unchanged,
                "overfit_visible": outcome.overfit_visible,
                "error": outcome.error,
                "completion": text,
            }
            for task, outcome, text in zip(tasks, outcomes, texts)
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
