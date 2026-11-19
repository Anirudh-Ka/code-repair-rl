"""Supervised fine-tuning baseline: teach the model to output the reference fix.

Same model, adapter and prompts as the RL run, but trained by cross-entropy on
the known-correct program instead of by reward. Unlike RL, this needs a
reference solution for every training task.

    python scripts/train_sft.py --data data/processed --out runs/sft
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from repair_rl.modeling import (  # noqa: E402
    collate, encode_answer, evaluate_policy, load_policy, logits_from,
)
from repair_rl.tasks import read_tasks  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--accumulate", type=int, default=2,
                   help="batches per optimiser step; effective batch = batch-size x accumulate")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--limit", type=int, default=0, help="use only this many training tasks")
    p.add_argument("--eval-limit", type=int, default=0, help="0 = the whole validation split")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    train = read_tasks(args.data / "train.jsonl")
    val = read_tasks(args.data / "val.jsonl")
    if args.limit:
        train = train[: args.limit]
    if args.eval_limit:
        val = val[: args.eval_limit]

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")
    log = (args.out / "log.jsonl").open("a")

    def record(row: dict) -> None:
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(json.dumps(row), flush=True)

    model, tok = load_policy(
        args.model, trainable=True, lora_rank=args.lora_rank, dtype=args.dtype
    )
    device = next(model.parameters()).device
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    examples = [
        encode_answer(tok, task, f"```python\n{task.reference_code}\n```") for task in train
    ]

    def validate(epoch: int) -> float:
        metrics, _, _ = evaluate_policy(
            model, tok, val, max_new_tokens=args.max_new_tokens, workers=args.workers
        )
        record({"epoch": epoch, "eval": metrics})
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # generation leaves a large cache behind
        return metrics["solve_rate"]

    best = validate(0)
    for epoch in range(1, args.epochs + 1):
        started = time.time()
        order = list(range(len(examples)))
        rng.shuffle(order)
        total, batches = 0.0, 0
        model.train()
        opt.zero_grad(set_to_none=True)
        for start in range(0, len(order), args.batch_size):
            batch = [examples[i] for i in order[start : start + args.batch_size]]
            ids, attention, labels = collate(batch, tok.pad_token_id, device)
            # Every prompt is at least `start` tokens, so no answer token comes earlier.
            start = min(len(prompt) for prompt, _ in batch)
            logits = logits_from(model, ids, attention, start)
            loss = torch.nn.functional.cross_entropy(
                logits.float().flatten(0, 1), labels[:, start:].flatten(), ignore_index=-100
            )
            (loss / args.accumulate).backward()
            total += loss.item()
            batches += 1
            # One optimiser step per `accumulate` batches (and at the end of the epoch).
            if batches % args.accumulate == 0 or start + args.batch_size >= len(order):
                torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
                opt.step()
                opt.zero_grad(set_to_none=True)
        record({"epoch": epoch, "loss": total / max(batches, 1),
                "seconds": round(time.time() - started, 1)})
        solve_rate = validate(epoch)
        if solve_rate > best:
            best = solve_rate
            model.save_pretrained(args.out / "best")
            record({"epoch": epoch, "saved": "best", "solve_rate": best})

    model.save_pretrained(args.out / "last")


if __name__ == "__main__":
    main()
