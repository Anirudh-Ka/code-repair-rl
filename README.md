# code-repair-rl

Post-training a small code LLM with reinforcement learning to fix bugs, where the
reward is whether the fixed program passes its unit tests.

The goal is a head-to-head comparison of post-training recipes on one task and one
model: supervised fine-tuning, preference optimisation, on-policy RL with a
verifiable reward, and RL with a reward learned from demonstrations by inverse RL.

## Results so far

Qwen2.5-Coder-0.5B-Instruct with a rank-16 LoRA adapter, greedy decoding, 416
held-out test tasks. Each trained model is the checkpoint with the best solve rate
on the 65 validation tasks. Multi-seed rows give the mean, then each seed.

| Method | Seeds | Test solve rate | Bug returned unchanged | Passed only the visible test |
|---|---|---|---|---|
| Untrained | 1 | 29.1% | 55.3% | 8.2% |
| Supervised fine-tuning | 3 | **71.2%** (67.8, 72.8, 72.8) | 10.3% | 3.0% |
| DPO, verifier-ranked pairs | 1 | 45.9% | 1.4% | 7.9% |
| GRPO, test reward | 3 | 65.5% (62.3, 66.6, 67.8) | 12.9% | 4.2% |

**Supervised fine-tuning on the reference fixes is best, and RL from the test
reward comes within about six points of it without ever seeing a correct
answer.** The supervised model is shown the reference fix for every training
task. The RL model only learns whether its own attempts passed. With three seeds
each (standard deviation 2.9 points for both) the gap is suggestive, not
established: the best RL seed equals the worst supervised seed.

Cost favours supervised training too: about 10 minutes on a T4 against 2 to 3
hours per GRPO run, almost all of it sampling and running tests.

DPO is well behind both. It was trained once, on 737 pairs of a passing and a
failing answer sampled from the untrained model, with untuned settings. Its
validation solve rate peaked after one epoch and fell in the second, and its
answers grew to a mean of 907 characters against about 210 for the other methods,
so the model drifted from the task rather than converging. It stopped returning
the bug unchanged almost entirely (1.4%) but only 29% of its solved fixes match
the reference. Treat this row as a first attempt, not as DPO's ceiling.

| Bug type | Tasks | Untrained | Supervised fine-tuning | DPO, verifier-ranked pairs | GRPO, test reward |
|---|---|---|---|---|---|
| Off-by-one constant | 171 | 26% | 69% | 43% | 67% |
| Arithmetic operator | 97 | 25% | 66% | 49% | 54% |
| Negated condition | 62 | 48% | 82% | 44% | 82% |
| Comparison operator | 37 | 41% | 65% | 51% | 59% |
| Shifted index | 31 | 10% | 88% | 52% | 73% |
| Shortened `range` | 12 | 17% | 75% | 33% | 67% |
| Boolean operator | 6 | 33% | 44% | 50% | 28% |

What the untrained model mostly does wrong is hand the buggy program back
untouched. Every method removes most of that. GRPO matches supervised training on
off-by-one constants and negated conditions and trails it most on arithmetic
operators and shifted indices.

Limits of these results:

- **Few seeds.** Three each for supervised fine-tuning and GRPO, one for DPO.
- **Small validation set.** Checkpoints were chosen on 65 tasks, where solve rates
  move by several points between evaluations. The test set played no part in
  selection.
- **"Solved" means the tests pass.** Each task has three tests. The share of
  solved fixes identical to the reference after formatting is 96% for supervised
  fine-tuning, 79% for GRPO and 29% for DPO. The rest pass by a different route
  and were not checked by hand.
- **One RL seed drifted to longer answers.** GRPO seed 0 learned to append comments
  or the example test after its fix (mean answer 393 characters). Seeds 1 and 2
  did not (about 207). Nothing in the reward discourages the extra text.
- **Hyperparameters were not tuned** for any method. GRPO and supervised training
  used learning rate 1e-4; a GRPO run at 5e-5 stopped at step 55 of 200 when it ran
  out of GPU memory and was not repeated. DPO used 5e-5 and beta 0.1.
- **Minibatch size differs between GRPO seeds.** Seed 0 used minibatches of 4 and
  seeds 1 and 2 used 2. Gradients are accumulated over the full batch either way,
  so the update is the same up to floating-point rounding.

Raw outputs, per-task records and training logs are in `results/`. The tables
above are produced by `python -I scripts/summarise_results.py`.

## Status

| Part | State |
|---|---|
| Bug-injection tool, sandboxed test runner, environment and reward | Built and unit-tested |
| Dataset (1,241 repair tasks from MBPP) | Built, committed in `data/processed/` |
| GRPO loss and advantages | Built and unit-tested, including a toy task the policy must learn |
| GRPO training and evaluation | Three seeds run (above) |
| Supervised fine-tuning baseline | Three seeds run (above) |
| DPO baseline on verifier-ranked pairs | One untuned run (above) |
| Reward learned by inverse RL | Written and unit-tested; first training runs in progress |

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
  irl.py        answer features and the MaxEnt IRL reward
  modeling.py   Hugging Face model loading, sampling, log-probabilities
scripts/
  build_dataset.py   MBPP -> repair tasks
  train_grpo.py      RL post-training with a LoRA adapter
  train_sft.py       supervised baseline on reference fixes
  make_pairs.py      sample fixes and pair passing with failing ones
  train_dpo.py       preference-optimisation baseline on those pairs
  sample_answers.py  sample answers and record their features
  fit_irl.py         fit the IRL reward from reference fixes and sampled answers
  summarise_results.py   rebuild the results tables from results/
  eval_model.py      solve rate overall and per bug type
kaggle/              driver and upload script for running on Kaggle GPUs
results/             outputs of completed runs
```

## Data attribution

The tasks are derived from [MBPP](https://github.com/google-research/google-research/tree/master/mbpp)
(Austin et al., 2021), released under CC BY 4.0. The programs in `data/processed/`
are modified from the originals by formatting normalisation and bug injection.
