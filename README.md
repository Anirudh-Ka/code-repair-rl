# code-repair-rl

Post-training a small code LLM with reinforcement learning to fix bugs, where the
reward is whether the fixed program passes its unit tests.

The goal is a head-to-head comparison of post-training recipes on one task and one
model: supervised fine-tuning, preference optimisation, on-policy RL with a
verifiable reward, and RL with a reward learned from demonstrations by inverse RL.

## Results so far

Qwen2.5-Coder-0.5B-Instruct with a rank-16 LoRA adapter, 200 GRPO steps (8 prompts
x 8 samples per step), greedy decoding, 416 held-out test tasks:

| Model | Test solve rate | Returned the bug unchanged | Passed only the visible test |
|---|---|---|---|
| Untrained | 29.1% (121/416) | 55.3% | 8.2% |
| GRPO, learning rate 1e-4 | **62.3%** (259/416) | 15.6% | 4.1% |

Training fixed 157 tasks the untrained model failed and broke 19 it had solved. The
95% intervals are about +/-4.5 points on each rate.

| Bug type | Tasks | Untrained | GRPO |
|---|---|---|---|
| Off-by-one constant | 171 | 26% | 65% |
| Arithmetic operator | 97 | 25% | 43% |
| Negated condition | 62 | 48% | 84% |
| Comparison operator | 37 | 41% | 59% |
| Shifted index | 31 | 10% | 77% |
| Shortened `range` | 12 | 17% | 58% |
| Boolean operator | 6 | 33% | 17% |

What the untrained model mostly does wrong is hand the buggy program back untouched.
RL removes most of that. The largest remaining failure is editing the wrong thing
(80 of 157 failures), and swapped arithmetic operators improve least.

Limits of this result:

- **One seed.** There is no run-to-run variance estimate yet.
- **One learning rate finished.** The 5e-5 run ran out of GPU memory at step 55 of
  200 (validation solve rate 75% at step 40). The cause is fixed in the code, but
  that run has not been repeated.
- **Small validation set.** The checkpoint was chosen on 65 validation tasks, where
  the solve rate went from 26% to 80%. The test set played no part in selection.
- **"Solved" means the tests pass.** Each task has three tests. 184 of the 259
  solved fixes are identical to the reference solution after formatting; the rest
  pass by a different route and were not checked by hand.
- **Answers got longer.** Mean answer length rose from 215 to 393 characters,
  because the trained model often appends comments or the example test after its
  fix. Nothing in the reward discourages that.

Raw outputs, per-task records and training logs are in `results/kaggle_v1/`.

## Status

| Part | State |
|---|---|
| Bug-injection tool, sandboxed test runner, environment and reward | Built and unit-tested |
| Dataset (1,241 repair tasks from MBPP) | Built, committed in `data/processed/` |
| GRPO loss and advantages | Built and unit-tested, including a toy task the policy must learn |
| GRPO training and evaluation | One full run on a Kaggle T4 (above) |
| Repeat seeds | Running |
| Supervised fine-tuning baseline | Written and smoke-tested; first full run in progress |
| DPO baseline on verifier-ranked pairs | Written and smoke-tested, not yet run in full |
| Reward learned by inverse RL | Not started |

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
  dpo.py        DPO loss (plain PyTorch)
  modeling.py   Hugging Face model loading, sampling, log-probabilities
scripts/
  build_dataset.py   MBPP -> repair tasks
  train_grpo.py      RL post-training with a LoRA adapter
  train_sft.py       supervised baseline on reference fixes
  make_pairs.py      sample fixes and pair passing with failing ones
  train_dpo.py       preference-optimisation baseline on those pairs
  eval_model.py      solve rate overall and per bug type
kaggle/              driver and upload script for running on Kaggle GPUs
results/             outputs of completed runs
```

## Data attribution

The tasks are derived from [MBPP](https://github.com/google-research/google-research/tree/master/mbpp)
(Austin et al., 2021), released under CC BY 4.0. The programs in `data/processed/`
are modified from the originals by formatting normalisation and bug injection.
