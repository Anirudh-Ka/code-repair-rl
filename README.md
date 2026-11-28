# code-repair-rl

Post-training a small code LLM to fix bugs, comparing four ways of teaching it:
supervised fine-tuning, preference optimisation (DPO), reinforcement learning
with a reward from running unit tests, and reinforcement learning with a reward
learned from demonstrations by inverse RL.

Everything runs on one model (Qwen2.5-Coder-0.5B-Instruct with a rank-16 LoRA
adapter), one task (repair a Python function containing one injected bug) and
free Kaggle T4 GPUs.

## Results

416 held-out test tasks, greedy decoding, one attempt per task. Multi-seed rows
give the mean, then each seed.

| Method | What it learns from | Seeds | Test solve rate | Bug returned unchanged |
|---|---|---|---|---|
| Untrained | | 1 | 29.1% | 55.3% |
| Supervised fine-tuning | the correct fix for every task | 3 | **71.2%** (67.8, 72.8, 72.8) | 10.3% |
| GRPO, test reward | pass or fail on hidden tests | 3 | 65.5% (62.3, 66.6, 67.8) | 12.9% |
| GRPO, IRL-learned reward | a reward fitted to the correct fixes; no hidden tests | 2 | 50.5% (45.2, 55.8) | 27.6% |
| DPO, verifier-ranked pairs | passing vs failing sampled answers | 1 | 45.9% | 1.4% |

What the numbers say:

1. **Supervised fine-tuning is best.** It is also cheapest: about 10 minutes on a
   T4, against 2 to 3 hours per GRPO run.
2. **RL from the test reward comes within about six points of it** without ever
   being shown a correct answer; it only learns whether its own attempts passed.
   With three seeds each (standard deviation 2.9 points for both) the gap is
   suggestive, not established: the best RL seed equals the worst supervised seed.
3. **A reward learned by inverse RL recovers part of that gain with no test
   execution on hidden tests at all**: 50.5% against 29.1% untrained. It is
   clearly weaker and less stable than the true reward (see below).
4. **DPO, as run here, is well behind.** One untuned run; treat it as a first
   attempt, not as DPO's ceiling.

The untrained model's main failure is handing the buggy program back untouched.
Every method reduces that.

### By bug type

| Bug type | Tasks | Untrained | Supervised | GRPO, test reward | GRPO, IRL reward | DPO |
|---|---|---|---|---|---|---|
| Off-by-one constant | 171 | 26% | 69% | 67% | 49% | 43% |
| Arithmetic operator | 97 | 25% | 66% | 54% | 45% | 49% |
| Negated condition | 62 | 48% | 82% | 82% | 60% | 44% |
| Comparison operator | 37 | 41% | 65% | 59% | 46% | 51% |
| Shifted index | 31 | 10% | 88% | 73% | 77% | 52% |
| Shortened `range` | 12 | 17% | 75% | 67% | 46% | 33% |
| Boolean operator | 6 | 33% | 44% | 28% | 0% | 50% |

GRPO with the test reward matches supervised training on off-by-one constants and
negated conditions and trails it most on arithmetic operators and shifted indices.

### The reward learned by inverse RL

The test reward needs hidden tests for every training task. The IRL experiment
asks how far RL gets without them, given only demonstrations of good fixes.

- **Demonstrations:** the reference fix for each of the 760 training tasks.
- **Model:** maximum-entropy IRL with a linear reward over eight features of an
  answer. Each feature uses only what the policy itself can see, the buggy program
  and the one visible test. The partition function is estimated from eight answers
  per task sampled from the untrained model. Test outcomes are not used in the fit.
- **RL:** the same GRPO setup, with the learned reward in place of the tests. The
  final adapter is reported, because choosing a checkpoint by validation tests
  would bring the verifier back in.

Fitted weights on standardised features:

| Feature | Weight |
|---|---|
| Differs from the buggy program on exactly one line | +1.14 |
| Passes the visible test | +1.13 |
| Still a valid program defining the task's functions | +0.07 |
| Has a complete code block | +0.01 |
| Identical to the buggy program | -0.22 |
| Relative change in program length | -0.31 |
| Number of changed lines (log) | -0.39 |
| Text outside the code block (log) | -0.69 |

The reward reads as "make a one-line change that passes the test you were shown,
and say nothing else". Checked against the hidden tests afterwards, it ranks a
passing sampled answer above a failing one 88% of the time (AUC 0.88).

What happened when training on it:

- **It works, but less well.** 45.2% and 55.8% on the test set, against 62 to 68%
  with the true reward.
- **It is unstable late in training.** Validation solve rate peaked near 70% around
  steps 120 to 140 in seed 0 and then fell to 57%; that seed's final model returns
  the bug unchanged on 41.6% of test tasks. With the true reward, every seed had
  its best validation score in the last 40 steps. During training, the share of
  sampled answers that pass all tests levelled off at 55 to 60% under the learned
  reward, against about 70% under the true one.
- **No sign of gaming the visible test.** The share of answers that pass only the
  visible test stays near the untrained level (7.5% against 8.2%), and 91% of the
  solved fixes are identical to the reference, the reward's preference for
  one-line edits at work.

This is plain MaxEnt IRL with hand-built features. A nonparametric Bayesian
treatment, with a Dirichlet-process prior over several reward functions to
separate demonstrators with different styles, is the natural extension and is
not implemented here.

### DPO

DPO was trained on 737 pairs, each a passing and a well-formed failing answer
sampled from the untrained model for the same task. Its validation solve rate
peaked after one epoch and fell in the second. Its answers grew to a mean of 907
characters against about 210 for the other methods, and only 29% of its solved
fixes match the reference, so the model drifted from the task rather than
converging on it.

### Limits

- **Few seeds.** Three each for supervised fine-tuning and GRPO, two for the IRL
  reward, one for DPO.
- **Small validation set.** Checkpoints for the supervised, DPO and test-reward
  runs were chosen on 65 validation tasks, where solve rates move by several
  points between evaluations. The test set played no part in selection. The IRL
  rows use the final checkpoint, which makes that comparison slightly unfavourable
  to them.
- **"Solved" means the tests pass.** Each task has three tests. The share of
  solved fixes identical to the reference after formatting is 96% for supervised
  fine-tuning, 91% for the IRL reward, 79% for the test reward and 29% for DPO.
  The rest pass by a different route and were not checked by hand.
- **The demonstrations are the supervised targets.** The IRL reward is fitted to
  the same reference fixes that supervised fine-tuning trains on, so this
  experiment shows what a learned reward can carry, not a way to avoid needing
  demonstrations.
- **One test-reward seed drifted to longer answers.** Seed 0 learned to append
  comments or the example test after its fix (mean answer 393 characters); seeds 1
  and 2 did not (about 207). Nothing in the test reward discourages extra text.
- **Hyperparameters were not tuned** for any method. GRPO and supervised training
  used learning rate 1e-4; DPO used 5e-5 and beta 0.1.
- **One small model, one synthetic bug distribution.** Bugs are single-point
  mutations of short MBPP solutions. Nothing here shows the ordering of methods
  would hold for a larger model or for real-world bugs.

Raw outputs, per-task records, training logs and the fitted reward are in
`results/`. The numbers in the tables above come from
`python -I scripts/summarise_results.py`.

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
# untrained model
python scripts/eval_model.py --tasks data/processed/test.jsonl --out runs/base_test.json

# RL with the test reward, then evaluate the adapter
python scripts/train_grpo.py --data data/processed --out runs/grpo
python scripts/eval_model.py --tasks data/processed/test.jsonl \
  --adapter runs/grpo/best --out runs/grpo_test.json

# supervised baseline
python scripts/train_sft.py --data data/processed --out runs/sft

# DPO baseline
python scripts/make_pairs.py --data data/processed --out runs/pairs.jsonl
python scripts/train_dpo.py --data data/processed --pairs runs/pairs.jsonl --out runs/dpo

# RL with the IRL-learned reward
python scripts/sample_answers.py --data data/processed --out runs/samples.jsonl
python scripts/fit_irl.py --data data/processed --samples runs/samples.jsonl \
  --out runs/irl_reward.json
python scripts/train_grpo.py --data data/processed --out runs/grpo_irl \
  --reward-model runs/irl_reward.json
```

`kaggle/kernel/run.py` is the driver that ran these on Kaggle; the runs behind
the tables used the settings recorded in `results/*/config_*.json`.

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

## License

The code is released under the [MIT License](LICENSE). The tasks in
`data/processed/` are derived from MBPP and remain under CC BY 4.0, as described
above.
