"""The repair task record and its JSONL serialisation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class RepairTask:
    """One bug-fixing episode: a buggy program and the tests that judge a fix."""

    task_id: str            # "<mbpp id>-<mutant index>"
    source_id: int          # MBPP task id; splits are by this, so no problem leaks
    split: str              # train | val | test
    description: str
    buggy_code: str
    reference_code: str
    tests: list[str]        # tests[:n_visible] go in the prompt, the rest stay hidden
    n_visible: int = 1
    setup_code: str = ""
    mutation: str = ""      # which operator injected the bug, e.g. "compare:Lt->LtE"
    buggy_results: list[bool] = field(default_factory=list)

    @property
    def visible_tests(self) -> list[str]:
        return self.tests[: self.n_visible]

    @property
    def hidden_tests(self) -> list[str]:
        return self.tests[self.n_visible :]


def write_tasks(path: str | Path, tasks: list[RepairTask]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for task in tasks:
            f.write(json.dumps(asdict(task)) + "\n")


def read_tasks(path: str | Path) -> list[RepairTask]:
    with Path(path).open() as f:
        return [RepairTask(**json.loads(line)) for line in f if line.strip()]
