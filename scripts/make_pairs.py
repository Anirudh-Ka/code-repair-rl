"""Build preference pairs for DPO by sampling fixes and running the tests.

For each training task, sample K answers from the model. Where some pass and
some fail, pair a passing answer (chosen) with a failing one (rejected). The
preference comes from the test verifier, not from a human or a judge model.

    python scripts/make_pairs.py --data data/processed --out runs/pairs.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from repair_rl.env import score_batch  # noqa: E402
from repair_rl.modeling import load_policy, render_prompts, sample  # noqa: E402
from repair_rl.tasks import read_tasks  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--pairs-per-task", type=int, default=2)
    p.add_argument("--gen-batch", type=int, default=32, help="sequences per generate call")
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    import torch
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    tasks = read_tasks(args.data / "train.jsonl")
    if args.limit:
        tasks = tasks[: args.limit]
    model, tok = load_policy(args.model, dtype=args.dtype)

    per_call = max(1, args.gen_batch // args.samples)
    pairs, with_pair, solved_any, sampled, solved = [], 0, 0, 0, 0
    for start in range(0, len(tasks), per_call):
        chunk = tasks[start : start + per_call]
        texts = sample(
            model, tok, render_prompts(tok, chunk),
            k=args.samples, max_new_tokens=args.max_new_tokens,
        ).texts
        repeated = [task for task in chunk for _ in range(args.samples)]
        outcomes = score_batch(repeated, texts, workers=args.workers)
        for i, task in enumerate(chunk):
            rows = range(i * args.samples, (i + 1) * args.samples)
            good = sorted({texts[r] for r in rows if outcomes[r].solved})
            # Rejected answers are well-formed but wrong: the contrast is about
            # correctness, not about formatting.
            bad = sorted({texts[r] for r in rows if outcomes[r].parses and not outcomes[r].solved})
            sampled += args.samples
            solved += sum(outcomes[r].solved for r in rows)
            solved_any += bool(good)
            if not good or not bad:
                continue
            with_pair += 1
            rng.shuffle(good)
            for chosen in good[: args.pairs_per_task]:
                pairs.append({"task_id": task.task_id, "chosen": chosen, "rejected": rng.choice(bad)})
        print(json.dumps({"tasks_done": start + len(chunk), "pairs": len(pairs)}), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for pair in pairs:
            f.write(json.dumps(pair) + "\n")
    stats = {
        "tasks": len(tasks), "samples_per_task": args.samples, "pairs": len(pairs),
        "tasks_with_a_pair": with_pair, "tasks_with_any_solved_sample": solved_any,
        "sample_solve_rate": solved / max(sampled, 1),
    }
    args.out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
