"""Preference-optimisation baseline: DPO on verifier-ranked pairs.

Pairs come from scripts/make_pairs.py. The frozen reference model is the
untrained base model, which is also where the adapter starts.

    python scripts/train_dpo.py --data data/processed --pairs runs/pairs.jsonl --out runs/dpo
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

from repair_rl.dpo import dpo_loss  # noqa: E402
from repair_rl.modeling import (  # noqa: E402
    answer_logprob, encode_answer, evaluate_policy, load_policy,
)
from repair_rl.tasks import read_tasks  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--pairs", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=1, help="pairs per forward pass")
    p.add_argument("--accumulate", type=int, default=8, help="batches per optimiser step")
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--evals-per-epoch", type=int, default=2)
    p.add_argument("--eval-limit", type=int, default=0, help="0 = the whole validation split")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    tasks = {t.task_id: t for t in read_tasks(args.data / "train.jsonl")}
    val = read_tasks(args.data / "val.jsonl")
    if args.eval_limit:
        val = val[: args.eval_limit]
    rows = [json.loads(line) for line in args.pairs.open() if line.strip()]
    if not rows:
        sys.exit(f"no pairs in {args.pairs}")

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
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    pad = tok.pad_token_id

    pairs = [
        (encode_answer(tok, tasks[r["task_id"]], r["chosen"]),
         encode_answer(tok, tasks[r["task_id"]], r["rejected"]))
        for r in rows
    ]
    # A fresh adapter leaves the model unchanged, so scoring the pairs now gives
    # the frozen reference model's log-probabilities.
    with torch.no_grad():
        reference = [
            (answer_logprob(model, [c], pad), answer_logprob(model, [r], pad)) for c, r in pairs
        ]
    record({"pairs": len(pairs), "reference_prefers_chosen":
            sum((c > r).item() for c, r in reference) / len(reference)})

    best = -1.0

    def validate(done: float) -> None:
        nonlocal best
        metrics, _, _ = evaluate_policy(
            model, tok, val, max_new_tokens=args.max_new_tokens, workers=args.workers
        )
        record({"epoch": round(done, 2), "eval": metrics})
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if done > 0 and metrics["solve_rate"] > best:
            model.save_pretrained(args.out / "best")
            record({"epoch": round(done, 2), "saved": "best", "solve_rate": metrics["solve_rate"]})
        best = max(best, metrics["solve_rate"])

    validate(0)
    per_epoch = (len(pairs) + args.batch_size - 1) // args.batch_size
    eval_at = {round(per_epoch * (k + 1) / args.evals_per_epoch) for k in range(args.evals_per_epoch)}
    for epoch in range(1, args.epochs + 1):
        started = time.time()
        order = list(range(len(pairs)))
        rng.shuffle(order)
        opt.zero_grad(set_to_none=True)
        total, stats, batches = 0.0, {}, 0
        for start in range(0, len(order), args.batch_size):
            idx = order[start : start + args.batch_size]
            policy_c = answer_logprob(model, [pairs[i][0] for i in idx], pad)
            policy_r = answer_logprob(model, [pairs[i][1] for i in idx], pad)
            ref_c = torch.cat([reference[i][0] for i in idx])
            ref_r = torch.cat([reference[i][1] for i in idx])
            loss, stats = dpo_loss(policy_c, policy_r, ref_c, ref_r, args.beta)
            (loss / args.accumulate).backward()
            total += loss.item()
            batches += 1
            if batches % args.accumulate == 0 or batches == per_epoch:
                torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
                opt.step()
                opt.zero_grad(set_to_none=True)
            if batches in eval_at:
                record({"epoch": epoch, "batches": batches, "loss": total / batches, **stats,
                        "seconds": round(time.time() - started, 1)})
                validate(epoch - 1 + batches / per_epoch)

    model.save_pretrained(args.out / "last")


if __name__ == "__main__":
    main()
