# code-repair-rl

Post-training a small code LLM with reinforcement learning to fix bugs, where the
reward is whether the fixed program passes its unit tests.

The goal is a head-to-head comparison of post-training recipes on one task and one
model: supervised fine-tuning, preference optimisation, on-policy RL with a
verifiable reward, and RL with a reward learned from demonstrations by inverse RL.

## Results so far

Qwen2.5-Coder-0.5B-Instruct with a rank-16 LoRA adapter, greedy decoding, 416
held-out test tasks. Each trained model is the checkpoint with the best solve rate
on the 65 validation tasks.

| Method | Test solve rate | Returned the bug unchanged | Passed only the visible test |
|---|---|---|---|
| Untrained | 29.1% | 55.3% | 8.2% |
| Supervised fine-tuning on reference fixes (1 seed) | 67.8% | 10.1% | 3.4% |
| GRPO with test-execution reward (3 seeds) | **65.5%** mean; 62.3, 66.6, 67.8 | 12.9% mean | 4.2% mean |

**RL from the test reward alone reaches about the same solve rate as supervised
training on the correct answers.** The supervised model is shown the reference
fix for every training task. The RL model never sees one: it only learns whether
its own attempts passed. Neither method beats the other here: the supervised
score sits at the top of the range of the three RL seeds, and a single test-set
proportion is uncertain by about +/-4.5 points.

Cost is not equal. Supervised training took about 10 minutes on a T4; each GRPO
run took 2 to 3 hours, almost all of it sampling and running tests.

The two methods solve different tasks. Comparing the supervised model with the
best RL seed, 238 tasks are solved by both, 44 only by the supervised model and
44 only by the RL model.

| Bug type | Tasks | Untrained | Supervised | GRPO (mean of 3) |
|---|---|---|---|---|
| Off-by-one constant | 171 | 26% | 64% | 67% |
| Arithmetic operator | 97 | 25% | 64% | 54% |
| Negated condition | 62 | 48% | 81% | 82% |
| Comparison operator | 37 | 41% | 68% | 59% |
| Shifted index | 31 | 10% | 84% | 73% |
| Shortened `range` | 12 | 17% | 58% | 67% |
| Boolean operator | 6 | 33% | 50% | 28% |

What the untrained model mostly does wrong is hand the buggy program back
untouched. Both methods remove most of that.

Limits of these results:

- **Few seeds.** Three for GRPO (standard deviation 2.9 points), one for
  supervised fine-tuning.
- **Small validation set.** Checkpoints were chosen on 65 tasks, where solve rates
  move by several points between evaluations. The test set played no part in
  selection.
- **"Solved" means the tests pass.** Each task has three tests. Of the fixes
  counted as solved, 79% of GRPO's (643 of 818 across seeds) and 95% of the
  supervised model's (269 of 282) are identical to the reference after
  formatting. The rest pass by a different route and were not checked by hand.
- **One RL seed drifted to longer answers.** Seed 0 learned to append comments or
  the example test after its fix (mean answer 393 characters against 215
  untrained). Seeds 1 and 2 did not (about 207). Nothing in the reward
  discourages the extra text.
- **Learning rate was not tuned.** GRPO used 1e-4 throughout. A 5e-5 run stopped at
  step 55 of 200 when it ran out of GPU memory and was not repeated.
- **Minibatch size differs between seeds.** Seed 0 used minibatches of 4 and seeds
  1 and 2 used 2. Gradients are accumulated over the full batch either way, so the
  update is the same up to floating-point rounding.

Raw outputs, per-task records and training logs are in `results/`.

## Status

| Part | State |
|---|---|
| Bug-injection tool, sandboxed test runner, environment and reward | Built and unit-tested |
| Dataset (1,241 repair tasks from MBPP) | Built, committed in `data/processed/` |
| GRPO loss and advantages | Built and unit-tested, including a toy task the policy must learn |
| GRPO training and evaluation | Three full runs on a Kaggle T4 (above) |
| Supervised fine-tuning baseline | One full run (above); two more seeds running |
| DPO baseline on verifier-ranked pairs | First full run in progress |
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
