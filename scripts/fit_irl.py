"""Fit the MaxEnt IRL reward from expert fixes and sampled answers.

Demonstrations are the reference fixes of the training tasks. The sampled
answers (scripts/sample_answers.py) stand in for everything else the policy
might have written. Test outcomes are read only for the diagnostics printed at
the end; the fit never sees them.

    python scripts/fit_irl.py --data data/processed --samples runs/samples.jsonl \
        --out runs/irl_reward.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from repair_rl.irl import FEATURES, features, fit_maxent  # noqa: E402
from repair_rl.tasks import read_tasks  # noqa: E402


def auc(positive: list[float], negative: list[float]) -> float:
    """Probability that a random solved answer outscores a random unsolved one."""
    if not positive or not negative:
        return float("nan")
    ranked = sorted([(s, 1) for s in positive] + [(s, 0) for s in negative])
    rank_sum, i = 0.0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        rank_sum += sum(label for _, label in ranked[i:j]) * (i + j + 1) / 2  # average rank
        i = j
    n_pos, n_neg = len(positive), len(negative)
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--samples", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--l2", type=float, default=0.1)
    p.add_argument("--steps", type=int, default=2000)
    args = p.parse_args()

    tasks = {t.task_id: t for t in read_tasks(args.data / "train.jsonl")}
    by_task: dict[str, list[dict]] = defaultdict(list)
    for line in args.samples.open():
        if line.strip():
            row = json.loads(line)
            by_task[row["task_id"]].append(row)

    ids = sorted(by_task)
    expert = [features(tasks[i], f"```python\n{tasks[i].reference_code}\n```") for i in ids]
    candidates = [[row["features"] for row in by_task[i]] for i in ids]
    model = fit_maxent(expert, candidates, l2=args.l2, steps=args.steps)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)

    # Diagnostics against the tests (not used above).
    solved = [model.reward(r["features"]) for i in ids for r in by_task[i] if r["solved"]]
    unsolved = [model.reward(r["features"]) for i in ids for r in by_task[i] if not r["solved"]]
    top_solved = sum(
        max(by_task[i], key=lambda r: model.reward(r["features"]))["solved"] for i in ids
    )
    report = {
        "tasks": len(ids),
        "answers": len(solved) + len(unsolved),
        "weights": dict(zip(FEATURES, (round(w, 3) for w in model.weights))),
        "expert_feature_means": dict(
            zip(FEATURES, (round(sum(col) / len(col), 3) for col in zip(*expert)))
        ),
        "sample_solve_rate": len(solved) / max(len(solved) + len(unsolved), 1),
        "auc_solved_vs_unsolved": auc(solved, unsolved),
        "top_reward_answer_solved_rate": top_solved / len(ids),
    }
    args.out.with_suffix(".report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
