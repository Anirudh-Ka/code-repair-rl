"""A reward learned from demonstrations by maximum-entropy inverse RL.

The verifiable reward in env.py runs hidden tests. This module asks what can be
learned without them: given only expert fixes (demonstrations) and unlabelled
answers sampled from the policy, recover a reward under which the expert's
answers are the likely ones.

An episode is a single action (the whole answer), so the MaxEnt model is

    P(answer | task) = exp(w . phi(task, answer)) / Z(task)

and Z is estimated from the sampled answers plus the demonstration. Every
feature is computed from what the policy itself can see: the buggy program and
the visible test. Hidden tests and reference solutions are never read here.
"""

from __future__ import annotations

import ast
import difflib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from .env import _FENCE
from .sandbox import run_tests
from .tasks import RepairTask

FEATURES = [
    "has_code_block",   # a complete fenced block is present
    "valid_program",    # it parses and still defines the task's functions
    "unchanged",        # identical to the buggy program
    "visible_pass",     # passes the test shown in the prompt
    "one_line_edit",    # differs from the buggy program on exactly one line
    "changed_lines",    # log(1 + number of differing lines)
    "size_change",      # relative change in program length
    "extra_text",       # log(1 + characters outside the code block)
]


def _defined(tree: ast.Module) -> set[str]:
    return {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }


def features(task: RepairTask, completion: str, *, per_test_seconds: float = 2.0) -> list[float]:
    """phi(task, answer), in the order of FEATURES."""
    phi = dict.fromkeys(FEATURES, 0.0)
    match = _FENCE.search(completion)
    if match is None:
        phi["extra_text"] = math.log1p(len(completion))
        return [phi[name] for name in FEATURES]

    phi["has_code_block"] = 1.0
    phi["extra_text"] = math.log1p(len(completion) - (match.end() - match.start()))
    code = match.group(1).strip()
    try:
        tree = ast.parse(code)
        normalised = ast.unparse(tree)
    except (SyntaxError, ValueError, RecursionError):
        return [phi[name] for name in FEATURES]
    if not _defined(ast.parse(task.buggy_code)) <= _defined(tree):
        return [phi[name] for name in FEATURES]

    phi["valid_program"] = 1.0
    phi["unchanged"] = float(normalised == task.buggy_code)
    before, after = task.buggy_code.splitlines(), normalised.splitlines()
    changed = sum(
        max(i2 - i1, j2 - j1)
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=before, b=after).get_opcodes()
        if op != "equal"
    )
    phi["one_line_edit"] = float(changed == 1)
    phi["changed_lines"] = math.log1p(changed)
    phi["size_change"] = abs(len(normalised) - len(task.buggy_code)) / max(len(task.buggy_code), 1)
    if phi["unchanged"] and len(task.buggy_results) >= task.n_visible:
        # The buggy program's results were recorded when the dataset was built.
        phi["visible_pass"] = float(all(task.buggy_results[: task.n_visible]))
    else:
        run = run_tests(code, task.visible_tests, task.setup_code, per_test_seconds=per_test_seconds)
        phi["visible_pass"] = float(run.all_passed)
    return [phi[name] for name in FEATURES]


@dataclass
class RewardModel:
    names: list[str]
    mean: list[float]
    std: list[float]
    weights: list[float]

    def reward(self, phi: list[float]) -> float:
        return sum(
            w * (x - m) / s for w, x, m, s in zip(self.weights, phi, self.mean, self.std)
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "RewardModel":
        model = cls(**json.loads(Path(path).read_text()))
        if model.names != FEATURES:
            raise ValueError(f"reward model features {model.names} do not match {FEATURES}")
        return model


def fit_maxent(
    expert: list[list[float]],
    candidates: list[list[list[float]]],
    *,
    l2: float = 0.1,
    steps: int = 2000,
    lr: float = 0.05,
) -> RewardModel:
    """Maximise the likelihood of each demonstration within its task's choice set.

    expert[i] is the demonstration's feature vector for task i; candidates[i] are
    the feature vectors of answers sampled for the same task. The choice set is
    the candidates plus the demonstration. `l2` is a Gaussian prior on the
    weights: demonstrations are nearly deterministic, so without it the
    likelihood has no finite maximum.
    """
    import torch

    if len(expert) != len(candidates) or not expert:
        raise ValueError("need one candidate set per demonstration")
    e = torch.tensor(expert, dtype=torch.float64)                    # [N, D]
    k = max(len(c) for c in candidates)
    d = e.shape[1]
    c = torch.zeros(len(candidates), k, d, dtype=torch.float64)      # [N, K, D]
    present = torch.zeros(len(candidates), k, dtype=torch.bool)
    for i, rows in enumerate(candidates):
        if rows:
            c[i, : len(rows)] = torch.tensor(rows, dtype=torch.float64)
            present[i, : len(rows)] = True

    pooled = torch.cat([e, c[present]], dim=0)
    mean = pooled.mean(dim=0)
    std = pooled.std(dim=0, correction=0).clamp_min(1e-6)
    e = (e - mean) / std
    c = (c - mean) / std

    w = torch.zeros(d, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([w], lr=lr)
    for _ in range(steps):
        expert_score = e @ w                                          # [N]
        scores = torch.cat([expert_score.unsqueeze(1), c @ w], dim=1)  # [N, 1 + K]
        valid = torch.cat([torch.ones(len(e), 1, dtype=torch.bool), present], dim=1)
        log_z = torch.logsumexp(scores.masked_fill(~valid, -torch.inf), dim=1)
        loss = -(expert_score - log_z).mean() + 0.5 * l2 * (w @ w)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return RewardModel(list(FEATURES), mean.tolist(), std.tolist(), w.detach().tolist())
