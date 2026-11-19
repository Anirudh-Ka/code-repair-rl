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

from repair_rl.env import build_messages  # noqa: E402
from repair_rl.modeling import evaluate_policy, load_policy, logits_from  # noqa: E402
from repair_rl.tasks import RepairTask, read_tasks  # noqa: E402


def encode(tok, task: RepairTask) -> tuple[list[int], list[int]]:
    """Token ids of the prompt and of the target answer (with its end-of-turn marker)."""
    messages = build_messages(task)
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    answer = {"role": "assistant", "content": f"```python\n{task.reference_code}\n```"}
    full = tok.apply_chat_template(messages + [answer], tokenize=False)
    if not full.startswith(prompt):
        raise ValueError("chat template does not extend the prompt with the answer")
    target = full[len(prompt):].rstrip("\n")
    return (
        tok(prompt, add_special_tokens=False).input_ids,
        tok(target, add_special_tokens=False).input_ids,
    )


def collate(examples: list[tuple[list[int], list[int]]], pad_id: int, device):
    """Right-pad a batch; the loss covers answer tokens only."""
    width = max(len(p) + len(t) for p, t in examples)
    ids = torch.full((len(examples), width), pad_id, dtype=torch.long)
    labels = torch.full((len(examples), width), -100, dtype=torch.long)
    attention = torch.zeros((len(examples), width), dtype=torch.long)
    for i, (prompt, target) in enumerate(examples):
        n = len(prompt) + len(target)
        ids[i, :n] = torch.tensor(prompt + target)
        labels[i, len(prompt):n] = torch.tensor(target)
        attention[i, :n] = 1
    return ids.to(device), attention.to(device), labels.to(device)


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
    examples = [encode(tok, task) for task in train]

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
