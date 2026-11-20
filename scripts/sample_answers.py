"""Sample answers from a model on the training tasks and record their features.

The output feeds scripts/fit_irl.py as the unlabelled answers that estimate the
MaxEnt partition function. `solved` is recorded for diagnostics only and is not
used when the reward is fitted.

    python scripts/sample_answers.py --data data/processed --out runs/samples.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from repair_rl.env import score_batch  # noqa: E402
from repair_rl.irl import features  # noqa: E402
from repair_rl.modeling import load_policy, render_prompts, sample  # noqa: E402
from repair_rl.tasks import read_tasks  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--gen-batch", type=int, default=32, help="sequences per generate call")
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    import torch
    torch.manual_seed(args.seed)
    tasks = read_tasks(args.data / "train.jsonl")
    if args.limit:
        tasks = tasks[: args.limit]
    model, tok = load_policy(args.model, dtype=args.dtype)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    per_call = max(1, args.gen_batch // args.samples)
    written = 0
    with args.out.open("w") as f, ThreadPoolExecutor(max_workers=args.workers) as pool:
        for start in range(0, len(tasks), per_call):
            chunk = tasks[start : start + per_call]
            texts = sample(
                model, tok, render_prompts(tok, chunk),
                k=args.samples, max_new_tokens=args.max_new_tokens,
            ).texts
            repeated = [task for task in chunk for _ in range(args.samples)]
            phis = list(pool.map(features, repeated, texts))
            outcomes = score_batch(repeated, texts, workers=args.workers)
            for task, text, phi, outcome in zip(repeated, texts, phis, outcomes):
                f.write(json.dumps({
                    "task_id": task.task_id, "completion": text,
                    "features": phi, "solved": outcome.solved,
                }) + "\n")
                written += 1
            print(json.dumps({"tasks_done": start + len(chunk), "answers": written}), flush=True)


if __name__ == "__main__":
    main()
