"""The repair environment: prompt, answer parsing, and the verifiable reward.

An episode is one turn. The model sees the task description, the buggy code and
the visible tests, and replies with the full corrected program in one fenced
block. The reward comes from executing every test, including hidden ones.
"""

from __future__ import annotations

import ast
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .sandbox import run_tests
from .tasks import RepairTask

SYSTEM_PROMPT = (
    "You are an expert Python programmer. The code you are given contains one bug. "
    "Reply with the complete corrected code in a single ```python block and nothing else."
)

REWARD_SOLVED = 1.0   # every test passes, hidden ones included
REWARD_VALID = 0.1    # well-formed answer that defines the right functions, but still wrong
REWARD_INVALID = 0.0  # no code block, or code that does not parse

_FENCE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)


def build_messages(task: RepairTask) -> list[dict[str, str]]:
    tests = "\n".join(task.visible_tests)
    user = (
        f"Task: {task.description}\n\n"
        f"Buggy code:\n```python\n{task.buggy_code}\n```\n\n"
        f"It must pass tests like this one:\n```python\n{tests}\n```"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def extract_code(completion: str) -> str | None:
    """The first complete fenced block, or None (a truncated fence does not count)."""
    match = _FENCE.search(completion)
    return match.group(1).strip() if match else None


def _top_level_names(code: str) -> set[str]:
    return {
        node.name
        for node in ast.parse(code).body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }


@dataclass(frozen=True)
class Outcome:
    reward: float
    solved: bool = False
    format_ok: bool = False        # a complete code block was present
    parses: bool = False
    defines_target: bool = False   # defines every top-level name the reference does
    unchanged: bool = False        # returned the buggy code as is
    visible_pass: bool = False
    hidden_pass: bool = False
    results: list[bool] = field(default_factory=list)
    error: str | None = None

    @property
    def overfit_visible(self) -> bool:
        """Passes the tests shown in the prompt but not the hidden ones."""
        return self.visible_pass and not self.solved


def score(task: RepairTask, completion: str, *, per_test_seconds: float = 2.0) -> Outcome:
    code = extract_code(completion)
    if code is None:
        return Outcome(REWARD_INVALID, error="no code block")
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError) as e:
        return Outcome(REWARD_INVALID, format_ok=True, error=f"does not parse: {e}")

    defined = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    defines_target = _top_level_names(task.reference_code) <= defined
    unchanged = ast.unparse(tree) == task.buggy_code
    if not defines_target:
        return Outcome(
            REWARD_INVALID, format_ok=True, parses=True, error="target function missing"
        )

    run = run_tests(code, task.tests, task.setup_code, per_test_seconds=per_test_seconds)
    visible = run.results[: task.n_visible]
    hidden = run.results[task.n_visible :]
    solved = run.all_passed
    return Outcome(
        reward=REWARD_SOLVED if solved else REWARD_VALID,
        solved=solved,
        format_ok=True,
        parses=True,
        defines_target=True,
        unchanged=unchanged,
        visible_pass=bool(visible) and all(visible),
        hidden_pass=bool(hidden) and all(hidden),
        results=run.results,
        error=run.error,
    )


def score_batch(
    tasks: list[RepairTask], completions: list[str], *, workers: int = 8
) -> list[Outcome]:
    """Score many completions at once; each runs in its own child process."""
    if len(tasks) != len(completions):
        raise ValueError(f"{len(tasks)} tasks but {len(completions)} completions")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(score, tasks, completions))


def summarise(outcomes: list[Outcome]) -> dict[str, float]:
    n = max(len(outcomes), 1)

    def rate(attr: str) -> float:
        return sum(bool(getattr(o, attr)) for o in outcomes) / n

    return {
        "n": len(outcomes),
        "solve_rate": rate("solved"),
        "mean_reward": sum(o.reward for o in outcomes) / n,
        "format_rate": rate("format_ok"),
        "parse_rate": rate("parses"),
        "unchanged_rate": rate("unchanged"),
        "overfit_visible_rate": rate("overfit_visible"),
    }
