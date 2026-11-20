"""Post-train a code LLM on the repair environment with GRPO and a LoRA adapter.

Each step: sample K fixes for each of P buggy programs, run the tests on every
fix, turn rewards into within-group advantages, and take clipped policy-gradient
updates. The adapter with the best validation solve rate is kept.

    python scripts/train_grpo.py --data data/processed --out runs/grpo
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from repair_rl.env import score_batch, summarise  # noqa: E402
from repair_rl.irl import RewardModel, features  # noqa: E402
from repair_rl.grpo import group_advantages, grpo_loss  # noqa: E402
from repair_rl.modeling import (  # noqa: E402
    completion_logprobs, evaluate_policy, load_policy, render_prompts, sample,
)
from repair_rl.tasks import read_tasks  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--prompts-per-step", type=int, default=8)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--ppo-epochs", type=int, default=2)
    p.add_argument("--minibatch", type=int, default=4)
    p.add_argument("--gen-batch", type=int, default=32, help="sequences per generate call")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--eval-limit", type=int, default=0, help="0 = the whole validation split")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reward-model", type=Path, default=None,
                   help="train on a learned reward (scripts/fit_irl.py) instead of the tests")
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    train = read_tasks(args.data / "train.jsonl")
    val = read_tasks(args.data / "val.jsonl")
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
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    def validate(step: int) -> float:
        metrics, _, _ = evaluate_policy(
            model, tok, val, max_new_tokens=args.max_new_tokens, workers=args.workers
        )
        record({"step": step, "eval": metrics})
        return metrics["solve_rate"]

    learned = RewardModel.load(args.reward_model) if args.reward_model else None
    best = validate(0)  # the untrained model: the number every later one is compared to

    for step in range(1, args.steps + 1):
        started = time.time()
        batch = rng.sample(train, args.prompts_per_step)

        # Sample in chunks of prompts so the generation cache fits in memory.
        per_chunk = max(1, args.gen_batch // args.group_size)
        groups = [batch[i : i + per_chunk] for i in range(0, len(batch), per_chunk)]
        rollouts = [
            sample(
                model, tok, render_prompts(tok, group),
                k=args.group_size, temperature=args.temperature,
                max_new_tokens=args.max_new_tokens,
            )
            for group in groups
        ]
        repeated = [task for task in batch for _ in range(args.group_size)]
        texts = [text for rollout in rollouts for text in rollout.texts]
        outcomes = score_batch(repeated, texts, workers=args.workers)

        device = rollouts[0].sequences.device
        if learned is None:
            values = [o.reward for o in outcomes]
        else:
            # The learned reward replaces the tests. `outcomes` is still computed
            # above, but only so the log shows the true solve rate.
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                values = [learned.reward(phi) for phi in pool.map(features, repeated, texts)]
        rewards = torch.tensor(values, device=device, dtype=torch.float32)
        advantages = group_advantages(rewards.view(len(batch), args.group_size)).view(-1)

        # One work item per minibatch: (rollout, rows within it, their advantages).
        # Groups where every sample earned the same reward have nothing to teach.
        work = []
        offset = 0
        for rollout in rollouts:
            n = rollout.sequences.shape[0]
            adv = advantages[offset : offset + n]
            offset += n
            rows = torch.nonzero(adv.abs() > 1e-6).squeeze(1)
            work += [(rollout, chunk, adv[chunk]) for chunk in rows.split(args.minibatch) if len(chunk)]
        informative = sum(len(chunk) for _, chunk, _ in work)
        row = {"step": step, "rollout": summarise(outcomes), "informative": informative}
        if learned is not None:
            row["mean_learned_reward"] = sum(values) / len(values)

        if work:
            with torch.no_grad():
                old = [
                    completion_logprobs(model, rollout, chunk, args.temperature)[0]
                    for rollout, chunk, _ in work
                ]
            stats: dict[str, float] = {}
            for _ in range(args.ppo_epochs):
                opt.zero_grad(set_to_none=True)
                total = 0.0
                for (rollout, chunk, adv), old_logp in zip(work, old):
                    new_logp, mask = completion_logprobs(model, rollout, chunk, args.temperature)
                    loss, stats = grpo_loss(new_logp, old_logp, mask, adv, args.clip_eps)
                    # Weight by chunk size so the sum is the full-batch gradient.
                    weight = len(chunk) / informative
                    (loss * weight).backward()
                    total += loss.item() * weight
                torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
                opt.step()
            row.update(loss=total, **stats)

        row["seconds"] = round(time.time() - started, 1)
        record(row)
        del rollouts, work
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if step % args.eval_every == 0 or step == args.steps:
            solve_rate = validate(step)
            # Picking a checkpoint by validation tests would leak the verifier into
            # a run that is meant to learn without it, so a learned-reward run keeps
            # only its final adapter.
            if learned is None and solve_rate > best:
                best = solve_rate
                model.save_pretrained(args.out / "best")
                record({"step": step, "saved": "best", "solve_rate": best})

    model.save_pretrained(args.out / "last")


if __name__ == "__main__":
    main()
