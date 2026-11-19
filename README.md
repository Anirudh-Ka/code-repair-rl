# code-repair-rl

Post-training a small code LLM with reinforcement learning to fix bugs, where the
reward is whether the fixed program passes its unit tests.

The goal is a head-to-head comparison of post-training recipes on one task and one
model: supervised fine-tuning, preference optimisation, on-policy RL with a
verifiable reward, and RL with a reward learned from demonstrations by inverse RL.

## Status

| Part | State |
|---|---|
| Bug-injection tool, sandboxed test runner, environment and reward | Built and unit-tested |
| Dataset (1,241 repair tasks from MBPP) | Built, committed in `data/processed/` |
| GRPO loss and advantages | Built and unit-tested, including a toy task the policy must learn |
| GRPO training and evaluation scripts for a Hugging Face model | Written, **not yet run on a GPU** |
| Supervised fine-tuning and DPO baselines | Not started |
| Reward learned by inverse RL | Not started |
| Results | None yet |

## The environment

An episode is one turn. The model is shown a task description, a program containing
one injected bug, and one example test. It replies with the corrected program. The
program is then executed against all of the task's tests, including the ones the
model never saw.

| Outcome | Reward |
|---|---|
| Every test passes | 1.0 |
| Valid Python that defines the right function, but a test fails | 0.1 |
| No code block, code that does not parse, or the function is missing | 0.0 |

There is no partial credit for passing some tests. The buggy program already passes
some of them, so partial credit would pay the model for copying its input.

### Guarding against reward hacking

- **Hidden tests.** Only the first test is in the prompt; the reward uses all of
  them. A fix that special-cases the visible input scores 0.1, and is counted
  separately as `overfit_visible_rate`.
- **The model cannot touch the tests.** It returns only a program; the tests live in
  the harness.
- **Copying the input never pays.** Every task's bug is confirmed to fail at least
  one test, and unchanged answers are counted as `unchanged_rate`.
- **Results cannot be forged from inside.** The candidate's output is discarded and
  results are reported on a channel tagged with a per-run random token.

The sandbox is a separate interpreter with CPU, memory, file-size and wall-clock
limits. It is not a security boundary: run training in a disposable VM or container.

## The dataset

Bugs are injected into MBPP reference solutions by seven AST mutation operators:
flipped comparisons, swapped arithmetic and boolean operators, off-by-one constants,
negated conditions, shortened `range` bounds and shifted indices. A mutant becomes a
task only if the problem's tests detect it.

| Split | Tasks | MBPP problems |
|---|---|---|
| train | 760 | 290 |
| val | 65 | 65 |
| test | 416 | 416 |

Splits follow MBPP's official problem ids, so no problem appears in two splits. 181
problems had no place for any operator to apply and 12 had no mutant the tests could
detect; both groups are left out. Off-by-one constants are about half of the training
tasks, so results are also reported per operator.

## Running it

The core needs only the Python standard library (PyTorch for the GRPO tests):

```bash
python -m unittest discover -s tests -v
```

To rebuild the dataset from MBPP:

```bash
mkdir -p data/raw
curl -L -o data/raw/mbpp.jsonl \
  https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl
python -I scripts/build_dataset.py --mbpp data/raw/mbpp.jsonl --out data/processed
```

Training and evaluation need `torch`, `transformers` and `peft`, and a GPU:

```bash
python scripts/eval_model.py --tasks data/processed/test.jsonl --out runs/base_test.json
python scripts/train_grpo.py --data data/processed --out runs/grpo
python scripts/eval_model.py --tasks data/processed/test.jsonl \
  --adapter runs/grpo/best --out runs/grpo_test.json
```

## Layout

```
src/repair_rl/
  mutate.py     bug injection
  sandbox.py    isolated test execution
  env.py        prompt, answer parsing, reward, metrics
  grpo.py       GRPO advantages and clipped loss (plain PyTorch)
  modeling.py   Hugging Face model loading, sampling, log-probabilities
scripts/
  build_dataset.py   MBPP -> repair tasks
  train_grpo.py      RL post-training with a LoRA adapter
  eval_model.py      solve rate overall and per bug type
```

## Data attribution

The tasks are derived from [MBPP](https://github.com/google-research/google-research/tree/master/mbpp)
(Austin et al., 2021), released under CC BY 4.0. The programs in `data/processed/`
are modified from the originals by formatting normalisation and bug injection.
