"""Build the repair dataset from MBPP.

For every MBPP problem whose reference solution passes its tests, inject
single-point bugs and keep the mutants that the tests detect. Splits follow
MBPP's official problem ids, so no problem appears in two splits.

    python -I scripts/build_dataset.py --mbpp data/raw/mbpp.jsonl --out data/processed
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from repair_rl.mutate import enumerate_mutants, normalise  # noqa: E402
from repair_rl.sandbox import run_tests  # noqa: E402
from repair_rl.tasks import RepairTask, write_tasks  # noqa: E402


def official_split(task_id: int) -> str | None:
    if 11 <= task_id <= 510:
        return "test"
    if 511 <= task_id <= 600:
        return "val"
    if 601 <= task_id <= 974:
        return "train"
    return None  # 1-10 are MBPP's few-shot examples


def build_problem(row: dict, per_problem: dict[str, int], seed: int) -> tuple[list[RepairTask], str]:
    """Returns the tasks for one MBPP problem and a status string for the stats."""
    split = official_split(row["task_id"])
    if split is None:
        return [], "few-shot"
    try:
        reference = normalise(row["code"])
    except (SyntaxError, ValueError, RecursionError):
        return [], "reference does not parse"

    setup = row.get("test_setup_code", "") or ""
    core = list(row["test_list"])
    extra = list(row.get("challenge_test_list") or [])
    run = run_tests(reference, core + extra, setup)
    if not all(run.results[: len(core)]):
        return [], "reference fails its tests"
    # Challenge tests are a bonus: keep the ones the reference really passes.
    tests = core + [t for t, ok in zip(extra, run.results[len(core):]) if ok]

    mutants = enumerate_mutants(reference)
    random.Random(seed * 100_003 + row["task_id"]).shuffle(mutants)

    tasks: list[RepairTask] = []
    for mutant in mutants:
        if len(tasks) >= per_problem[split]:
            break
        result = run_tests(mutant.code, tests, setup)
        if result.all_passed:
            continue  # the tests cannot see this bug, so a fix could not be verified
        tasks.append(RepairTask(
            task_id=f"{row['task_id']}-{len(tasks)}",
            source_id=row["task_id"],
            split=split,
            description=row["text"],
            buggy_code=mutant.code,
            reference_code=reference,
            tests=tests,
            n_visible=1,
            setup_code=setup,
            mutation=mutant.label,
            buggy_results=result.results,
        ))
    return tasks, "ok" if tasks else "no detectable mutant"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--mbpp", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--train-per-problem", type=int, default=3)
    parser.add_argument("--eval-per-problem", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    # Some MBPP solutions use old-style regex escapes; parsing them is noisy but fine.
    warnings.filterwarnings("ignore", category=SyntaxWarning)

    rows = [json.loads(line) for line in args.mbpp.open() if line.strip()]
    per_problem = {
        "train": args.train_per_problem,
        "val": args.eval_per_problem,
        "test": args.eval_per_problem,
    }
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        built = list(pool.map(lambda r: build_problem(r, per_problem, args.seed), rows))

    by_split: dict[str, list[RepairTask]] = {"train": [], "val": [], "test": []}
    statuses: Counter[str] = Counter()
    for tasks, status in built:
        statuses[status] += 1
        for task in tasks:
            by_split[task.split].append(task)

    stats = {"seed": args.seed, "problems": dict(statuses), "splits": {}}
    for split, tasks in by_split.items():
        write_tasks(args.out / f"{split}.jsonl", tasks)
        stats["splits"][split] = {
            "tasks": len(tasks),
            "problems": len({t.source_id for t in tasks}),
            "operators": dict(Counter(t.mutation.split(":")[0] for t in tasks).most_common()),
        }
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
