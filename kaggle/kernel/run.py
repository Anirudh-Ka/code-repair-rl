#!/usr/bin/env python
"""Kaggle driver: run each configured training job, then evaluate its adapters on
the test split. One lane of work per GPU.

Code and data come from the attached code dataset (see kaggle/push.sh). Everything
written under /kaggle/working/runs becomes the kernel's output.
"""
import glob
import os
import shutil
import subprocess
import sys
import threading

MODEL = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
# One training run per entry: name -> (script, arguments). With two GPUs the
# runs are dealt out across them in order.
RUNS_DIR = "/kaggle/working/runs"
REWARD = f"{RUNS_DIR}/irl_reward.json"
GRPO = ["--steps", "200", "--prompts-per-step", "8", "--group-size", "8", "--lr", "1e-4",
        "--minibatch", "2", "--gen-batch", "32", "--eval-every", "20", "--workers", "4"]
RUNS = {
    "grpo_irl_seed0": ("train_grpo.py", GRPO + ["--reward-model", REWARD, "--seed", "0"]),
    "grpo_irl_seed1": ("train_grpo.py", GRPO + ["--reward-model", REWARD, "--seed", "1"]),
}
# Jobs that run first, in order, on one GPU: (tag, script, arguments).
PREPARE = [
    ("sample_answers", "sample_answers.py",
     ["--model", "Qwen/Qwen2.5-Coder-0.5B-Instruct", "--data", "data/processed",
      "--out", f"{RUNS_DIR}/samples.jsonl", "--workers", "4"]),
    ("fit_irl", "fit_irl.py",
     ["--data", "data/processed", "--samples", f"{RUNS_DIR}/samples.jsonl", "--out", REWARD]),
]
EVAL_BASE = False  # the untrained model's test score is already in results/kaggle_v1

W = "/kaggle/working"
found = glob.glob("/kaggle/input/**/scripts/train_grpo.py", recursive=True)
if not found:
    sys.exit("code dataset not attached: scripts/train_grpo.py not found under /kaggle/input")
repo = os.path.join(W, "repo")
shutil.rmtree(repo, ignore_errors=True)
shutil.copytree(os.path.dirname(os.path.dirname(found[0])), repo)
runs = os.path.join(W, "runs")
os.makedirs(runs, exist_ok=True)

# Kaggle's image ships an old torchao that makes peft raise when it builds LoRA layers.
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
if subprocess.run([sys.executable, "-c", "import peft"], capture_output=True).returncode != 0:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft"], check=True)
subprocess.run([sys.executable, "-c", (
    "import torch, transformers, peft; print('torch', torch.__version__, 'transformers', "
    "transformers.__version__, 'peft', peft.__version__, 'gpus', torch.cuda.device_count())"
)], check=True)
gpus = int(subprocess.run(
    [sys.executable, "-c", "import torch; print(torch.cuda.device_count())"],
    capture_output=True, text=True, check=True,
).stdout.strip())
if gpus == 0:
    sys.exit("no GPU in this session")

TEST = os.path.join(repo, "data/processed/test.jsonl")
failures = []


def run(tag, gpu, script, args):
    """Run one script on one GPU, echoing its JSON log lines with a tag."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    cmd = [sys.executable, os.path.join(repo, "scripts", script)] + args
    with open(os.path.join(runs, f"{tag}.log"), "w") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, cwd=repo)
        for line in proc.stdout:
            log.write(line)
            log.flush()
            if line.startswith("{") or "Error" in line or "Traceback" in line:
                print(f"[{tag}] {line.rstrip()[:600]}", flush=True)
        if proc.wait() != 0:
            failures.append(tag)
            print(f"[{tag}] FAILED with exit code {proc.returncode}", flush=True)
    return proc.returncode == 0


def evaluate(tag, gpu, adapter=None):
    args = ["--model", MODEL, "--tasks", TEST, "--out", os.path.join(runs, f"{tag}.json")]
    if adapter:
        args += ["--adapter", adapter]
    return run(tag, gpu, "eval_model.py", args)


def train_and_test(name, script, extra, gpu):
    out = os.path.join(runs, name)
    ok = run(f"train_{name}", gpu, script,
             ["--model", MODEL, "--data", os.path.join(repo, "data/processed"),
              "--out", out] + extra)
    if not ok:
        return
    # "best" exists only if some checkpoint beat the untrained model on validation.
    for which in ("best", "last"):
        adapter = os.path.join(out, which)
        if os.path.isdir(adapter):
            evaluate(f"test_{name}_{which}", gpu, adapter)


def lane(gpu, jobs):
    for job in jobs:
        job(gpu)


for tag, script, extra in PREPARE:
    if not run(tag, 0, script, extra):
        sys.exit(f"failed: {tag}")

lanes = [[] for _ in range(gpus)]
if EVAL_BASE:
    lanes[-1].append(lambda gpu: evaluate("test_base", gpu))
for name, (script, extra) in RUNS.items():
    # Each run joins the lane with the fewest jobs queued so far.
    min(lanes, key=len).append(
        lambda gpu, name=name, script=script, extra=extra: train_and_test(name, script, extra, gpu)
    )

threads = [threading.Thread(target=lane, args=(g, jobs)) for g, jobs in enumerate(lanes)]
for t in threads:
    t.start()
for t in threads:
    t.join()

shutil.rmtree(repo, ignore_errors=True)  # keep the kernel output to results only
if failures:
    sys.exit(f"failed: {failures}")
print("all jobs finished", flush=True)
