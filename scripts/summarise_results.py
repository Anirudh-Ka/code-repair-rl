"""Print the results tables in the README from the files under results/.

    python -I scripts/summarise_results.py
"""

from __future__ import annotations

import ast
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from repair_rl.env import extract_code  # noqa: E402
from repair_rl.tasks import read_tasks  # noqa: E402

# Method -> test result files, one per seed.
METHODS = {
    "Untrained": ["kaggle_v1/test_base.json"],
    "Supervised fine-tuning": [
        "kaggle_v2/test_sft_seed0.json", "kaggle_v3/test_sft_seed1.json",
        "kaggle_v3/test_sft_seed2.json",
    ],
    "DPO, verifier-ranked pairs": ["kaggle_v3/test_dpo_seed0.json"],
    "GRPO, test reward": [
        "kaggle_v1/test_grpo_lr1e-4.json", "kaggle_v2/test_grpo_seed1.json",
        "kaggle_v2/test_grpo_seed2.json",
    ],
    "GRPO, IRL-learned reward": [
        "kaggle_v4/test_grpo_irl_seed0.json", "kaggle_v4/test_grpo_irl_seed1.json",
    ],
}
OPERATORS = {
    "const": "Off-by-one constant", "binop": "Arithmetic operator",
    "cond": "Negated condition", "compare": "Comparison operator",
    "index": "Shifted index", "range": "Shortened `range`", "boolop": "Boolean operator",
}


def normalise(code: str | None) -> str | None:
    try:
        return ast.unparse(ast.parse(code or ""))
    except (SyntaxError, ValueError, RecursionError):
        return None


def pct(values: list[float]) -> str:
    mean = 100 * statistics.mean(values)
    if len(values) == 1:
        return f"{mean:.1f}%"
    return f"{mean:.1f}% ({', '.join(f'{100 * v:.1f}' for v in values)})"


def main() -> None:
    tasks = {t.task_id: t for t in read_tasks(ROOT / "data/processed/test.jsonl")}
    runs: dict[str, list[dict[str, dict]]] = {}
    for method, files in METHODS.items():
        found = [ROOT / "results" / f for f in files if (ROOT / "results" / f).exists()]
        if found:
            runs[method] = [
                {e["task_id"]: e for e in json.loads(f.read_text())["episodes"]} for f in found
            ]

    def rate(run: dict[str, dict], key: str, ids=None) -> float:
        ids = list(run) if ids is None else ids
        return sum(bool(run[i][key]) for i in ids) / len(ids)

    print("| Method | Seeds | Test solve rate | Bug returned unchanged | Passed only the visible test |")
    print("|---|---|---|---|---|")
    for method, seeds in runs.items():
        print(f"| {method} | {len(seeds)} | {pct([rate(r, 'solved') for r in seeds])} | "
              f"{100 * statistics.mean(rate(r, 'unchanged') for r in seeds):.1f}% | "
              f"{100 * statistics.mean(rate(r, 'overfit_visible') for r in seeds):.1f}% |")

    print("\n| Bug type | Tasks | " + " | ".join(runs) + " |")
    print("|---|---|" + "---|" * len(runs))
    for op, label in OPERATORS.items():
        ids = [i for i, t in tasks.items() if t.mutation.startswith(op + ":")]
        cells = [f"{100 * statistics.mean(rate(r, 'solved', ids) for r in seeds):.0f}%"
                 for seeds in runs.values()]
        print(f"| {label} | {len(ids)} | " + " | ".join(cells) + " |")

    print("\nOther statistics:")
    for method, seeds in runs.items():
        solved = sum(e["solved"] for r in seeds for e in r.values())
        exact = sum(
            e["solved"] and normalise(extract_code(e["completion"])) == tasks[i].reference_code
            for r in seeds for i, e in r.items()
        )
        chars = statistics.mean(len(e["completion"]) for r in seeds for e in r.values())
        rates = [rate(r, "solved") for r in seeds]
        spread = f", sd {100 * statistics.stdev(rates):.1f}" if len(rates) > 1 else ""
        print(f"- {method}: {solved} solved over {len(seeds)} seed(s){spread}; "
              f"{exact} identical to the reference ({100 * exact / max(solved, 1):.0f}%); "
              f"mean answer {chars:.0f} characters")


if __name__ == "__main__":
    main()
