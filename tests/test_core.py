"""Tests for the mutator, sandbox, environment and GRPO maths.

    python -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from repair_rl.env import (  # noqa: E402
    REWARD_INVALID, REWARD_SOLVED, REWARD_VALID,
    build_messages, extract_code, score, score_batch, summarise,
)
from repair_rl.mutate import enumerate_mutants, normalise  # noqa: E402
from repair_rl.sandbox import run_tests  # noqa: E402
from repair_rl.tasks import RepairTask, read_tasks, write_tasks  # noqa: E402

REFERENCE = normalise(
    "def count_below(xs, limit):\n"
    "    n = 0\n"
    "    for x in xs:\n"
    "        if x < limit:\n"
    "            n += 1\n"
    "    return n\n"
)
BUGGY = REFERENCE.replace("x < limit", "x <= limit")
TESTS = [
    "assert count_below([1, 2, 3], 3) == 2",
    "assert count_below([], 5) == 0",
    "assert count_below([5, 5, 1], 5) == 1",
]
TASK = RepairTask(
    task_id="t-0", source_id=0, split="train", description="Count items below a limit.",
    buggy_code=BUGGY, reference_code=REFERENCE, tests=TESTS, n_visible=1,
)


def fenced(code: str) -> str:
    return f"```python\n{code}\n```"


class MutateTests(unittest.TestCase):
    def test_mutants_are_distinct_single_edits_that_compile(self):
        mutants = enumerate_mutants(REFERENCE)
        codes = [m.code for m in mutants]
        self.assertGreater(len(mutants), 3)
        self.assertEqual(len(codes), len(set(codes)))
        self.assertNotIn(REFERENCE, codes)
        for code in codes:
            compile(code, "<m>", "exec")

    def test_expected_operators_fire(self):
        labels = {m.label for m in enumerate_mutants(REFERENCE)}
        self.assertIn("compare:Lt->LtE", labels)
        self.assertIn("cond:negate", labels)
        self.assertIn("const:+1", labels)
        self.assertIn(BUGGY, [m.code for m in enumerate_mutants(REFERENCE)])

    def test_range_and_index_operators(self):
        src = "def f(xs):\n    return [xs[i] for i in range(len(xs))]\n"
        labels = {m.label for m in enumerate_mutants(src)}
        self.assertIn("range:stop-1", labels)
        self.assertIn("index:+1", labels)

    def test_deterministic(self):
        self.assertEqual(enumerate_mutants(REFERENCE), enumerate_mutants(REFERENCE))


class SandboxTests(unittest.TestCase):
    def test_reference_passes_and_bug_is_detected(self):
        self.assertTrue(run_tests(REFERENCE, TESTS).all_passed)
        self.assertEqual(run_tests(BUGGY, TESTS).results, [False, True, False])

    def test_syntax_error_fails_everything(self):
        run = run_tests("def broken(:", TESTS)
        self.assertEqual(run.results, [False, False, False])
        self.assertIn("SyntaxError", run.error)

    def test_infinite_loop_is_cut_off_per_test(self):
        code = "def count_below(xs, limit):\n    while xs:\n        pass\n    return 0\n"
        run = run_tests(code, TESTS, per_test_seconds=0.5)
        self.assertEqual(run.results, [False, True, False])

    def test_exit_and_forged_output_do_not_pass(self):
        for code in (
            "import sys\nsys.exit(0)",
            "import os\nos._exit(0)",
            "import json\nprint(json.dumps({'results': [True, True, True], 'error': None}))\n"
            "def count_below(xs, limit):\n    return -1",
        ):
            self.assertFalse(run_tests(code, TESTS).all_passed, code)

    def test_memory_limit(self):
        code = "def count_below(xs, limit):\n    return len(bytearray(2 << 30))\n"
        self.assertFalse(any(run_tests(code, TESTS, memory_mb=256).results))

    def test_setup_code_is_available(self):
        run = run_tests("def f():\n    return math.pi", ["assert f() > 3"], setup="import math")
        self.assertTrue(run.all_passed)

    def test_no_tests_is_not_a_pass(self):
        self.assertFalse(run_tests(REFERENCE, []).all_passed)


class EnvTests(unittest.TestCase):
    def test_prompt_shows_only_visible_tests(self):
        user = build_messages(TASK)[1]["content"]
        self.assertIn(TESTS[0], user)
        self.assertNotIn(TESTS[1], user)
        self.assertNotIn(TESTS[2], user)
        self.assertIn(BUGGY, user)
        self.assertNotIn("x < limit", user)

    def test_extract_code(self):
        self.assertEqual(extract_code("Here:\n```python\nx = 1\n```\ndone"), "x = 1")
        self.assertEqual(extract_code("```\nx = 1\n```"), "x = 1")
        self.assertIsNone(extract_code("x = 1"))
        self.assertIsNone(extract_code("```python\nx = 1"))  # truncated

    def test_reward_levels(self):
        solved = score(TASK, fenced(REFERENCE))
        self.assertEqual(solved.reward, REWARD_SOLVED)
        self.assertTrue(solved.solved and solved.hidden_pass and not solved.unchanged)

        copied = score(TASK, fenced(BUGGY))
        self.assertEqual(copied.reward, REWARD_VALID)
        self.assertTrue(copied.unchanged and not copied.solved)

        self.assertEqual(score(TASK, "no code here").reward, REWARD_INVALID)
        self.assertEqual(score(TASK, fenced("def count_below(:")).reward, REWARD_INVALID)
        self.assertEqual(score(TASK, fenced("def other():\n    pass")).reward, REWARD_INVALID)

    def test_special_casing_the_visible_test_is_flagged_not_rewarded(self):
        hack = (
            "def count_below(xs, limit):\n"
            "    if xs == [1, 2, 3] and limit == 3:\n"
            "        return 2\n"
            "    return -1\n"
        )
        outcome = score(TASK, fenced(hack))
        self.assertTrue(outcome.visible_pass)
        self.assertFalse(outcome.solved)
        self.assertTrue(outcome.overfit_visible)
        self.assertEqual(outcome.reward, REWARD_VALID)

    def test_score_batch_and_summary(self):
        completions = [fenced(REFERENCE), fenced(BUGGY), "nothing", fenced(REFERENCE)]
        outcomes = score_batch([TASK] * 4, completions, workers=4)
        summary = summarise(outcomes)
        self.assertEqual(summary["n"], 4)
        self.assertAlmostEqual(summary["solve_rate"], 0.5)
        self.assertAlmostEqual(summary["format_rate"], 0.75)
        self.assertAlmostEqual(summary["unchanged_rate"], 0.25)
        with self.assertRaises(ValueError):
            score_batch([TASK], [])

    def test_tasks_round_trip(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "tasks.jsonl"
            write_tasks(path, [TASK])
            self.assertEqual(read_tasks(path), [TASK])


class GrpoTests(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        self.torch = torch

    def test_group_advantages(self):
        from repair_rl.grpo import group_advantages
        torch = self.torch
        adv = group_advantages(torch.tensor([[1.0, 0.0, 0.0, 1.0], [0.1, 0.1, 0.1, 0.1]]))
        self.assertTrue(torch.allclose(adv[0], torch.tensor([1.0, -1.0, -1.0, 1.0]), atol=1e-4))
        self.assertTrue(torch.equal(adv[1], torch.zeros(4)))  # no signal in a tied group

    def test_first_step_gradient_matches_reinforce(self):
        from repair_rl.grpo import grpo_loss
        torch = self.torch
        torch.manual_seed(0)
        new = torch.randn(3, 5, requires_grad=True)
        mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0]])
        adv = torch.tensor([1.0, -0.5, 2.0])
        loss, stats = grpo_loss(new, new.detach(), mask, adv)
        loss.backward()
        # With ratio = 1 the surrogate reduces to advantage-weighted log-likelihood.
        expected = -(adv[:, None] * mask / mask.sum(1, keepdim=True)) / 3
        self.assertTrue(torch.allclose(new.grad, expected, atol=1e-6))
        self.assertAlmostEqual(stats["approx_kl"], 0.0, places=6)
        self.assertEqual(stats["clip_frac"], 0.0)

    def test_clipping_stops_gradient_when_already_moved_far(self):
        from repair_rl.grpo import grpo_loss
        torch = self.torch
        old = torch.zeros(1, 2)
        new = torch.full((1, 2), 1.0, requires_grad=True)  # ratio e > 1.2
        loss, stats = grpo_loss(new, old, torch.ones(1, 2), torch.tensor([1.0]))
        loss.backward()
        self.assertTrue(torch.equal(new.grad, torch.zeros(1, 2)))
        self.assertEqual(stats["clip_frac"], 1.0)

    def test_policy_learns_on_a_toy_task(self):
        """Sample, score, update: the mean reward must climb to near the optimum."""
        from repair_rl.grpo import group_advantages, grpo_loss, token_logprobs
        torch = self.torch
        torch.manual_seed(0)
        groups, k, length, vocab, target = 4, 16, 4, 8, 3
        logits = torch.zeros(length, vocab, requires_grad=True)
        opt = torch.optim.Adam([logits], lr=0.1)

        def rollout():
            with torch.no_grad():
                dist = torch.distributions.Categorical(logits=logits)
                tokens = dist.sample((groups * k,))
                old = token_logprobs(logits.expand(groups * k, -1, -1), tokens)
                rewards = (tokens == target).float().mean(dim=1)
            return tokens, old, rewards

        first = rollout()[2].mean().item()
        for _ in range(150):
            tokens, old, rewards = rollout()
            adv = group_advantages(rewards.view(groups, k)).view(-1)
            for _ in range(2):  # two PPO epochs per batch of rollouts
                new = token_logprobs(logits.expand(groups * k, -1, -1), tokens)
                loss, _ = grpo_loss(new, old, torch.ones_like(new), adv)
                opt.zero_grad()
                loss.backward()
                opt.step()
        last = rollout()[2].mean().item()
        self.assertLess(first, 0.3)
        self.assertGreater(last, 0.9)


class DpoTests(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        self.torch = torch

    def test_loss_is_log2_when_policy_equals_reference(self):
        from repair_rl.dpo import dpo_loss
        torch = self.torch
        c, r = torch.tensor([-3.0, -5.0]), torch.tensor([-4.0, -2.0])
        loss, stats = dpo_loss(c, r, c, r)
        self.assertAlmostEqual(loss.item(), 0.6931, places=3)
        self.assertEqual(stats["margin"], 0.0)
        self.assertEqual(stats["prefers_chosen"], 0.5)

    def test_gradient_raises_chosen_and_lowers_rejected(self):
        from repair_rl.dpo import dpo_loss
        torch = self.torch
        c = torch.tensor([-3.0], requires_grad=True)
        r = torch.tensor([-3.0], requires_grad=True)
        loss, _ = dpo_loss(c, r, c.detach(), r.detach())
        loss.backward()
        self.assertLess(c.grad.item(), 0)     # descending the loss raises chosen
        self.assertGreater(r.grad.item(), 0)  # ... and lowers rejected

    def test_wider_margin_means_lower_loss(self):
        from repair_rl.dpo import dpo_loss
        torch = self.torch
        ref = torch.tensor([-3.0])
        small, _ = dpo_loss(torch.tensor([-2.0]), ref, ref, ref)
        large, _ = dpo_loss(torch.tensor([0.0]), ref, ref, ref)
        self.assertLess(large.item(), small.item())


if __name__ == "__main__":
    unittest.main()
