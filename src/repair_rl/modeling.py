"""Hugging Face glue: load the policy, sample completions, score log-probabilities.

Needs `transformers` and `peft`; everything else in the package runs without them.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .env import Outcome, build_messages, score_batch, summarise
from .grpo import token_logprobs
from .tasks import RepairTask

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_policy(
    model_name: str,
    *,
    adapter: str | None = None,
    trainable: bool = False,
    lora_rank: int = 16,
    dtype: str = "float32",
    device: str | None = None,
):
    """Base model, plus either a saved LoRA adapter or (if trainable) a fresh one."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"  # generation continues from the right edge
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_name)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    elif trainable:
        # No dropout: the log-probabilities recorded at sampling time must be
        # reproducible when the same tokens are re-scored during the update.
        model = get_peft_model(model, LoraConfig(
            r=lora_rank, lora_alpha=2 * lora_rank, lora_dropout=0.0,
            target_modules=LORA_TARGETS, task_type="CAUSAL_LM",
        ))
    model.to(device=device, dtype=getattr(torch, dtype))
    model.eval()
    return model, tok


def render_prompts(tok, tasks: list[RepairTask]) -> list[str]:
    return [
        tok.apply_chat_template(build_messages(t), tokenize=False, add_generation_prompt=True)
        for t in tasks
    ]


def _eos_ids(model, tok) -> list[int]:
    ids = model.generation_config.eos_token_id
    if ids is None:
        ids = tok.eos_token_id
    return [ids] if isinstance(ids, int) else list(ids)


@dataclass
class Rollout:
    sequences: torch.Tensor   # [N, P + L] prompt (left-padded) then completion
    attention: torch.Tensor   # [N, P + L]
    mask: torch.Tensor        # [N, L] completion tokens up to and including EOS
    prompt_len: int
    texts: list[str]          # decoded completions; rows i*k .. i*k+k-1 belong to prompt i


@torch.no_grad()
def sample(
    model,
    tok,
    prompts: list[str],
    *,
    k: int = 1,
    max_new_tokens: int = 384,
    temperature: float = 1.0,
    greedy: bool = False,
) -> Rollout:
    device = next(model.parameters()).device
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    # Sample from the raw (tempered) model distribution and nothing else: any
    # top-p, top-k or repetition penalty would make the behaviour policy differ
    # from the log-probabilities the update is computed with.
    if greedy:
        decoding = dict(do_sample=False, temperature=None, top_p=None, top_k=None)
    else:
        decoding = dict(do_sample=True, temperature=temperature, top_p=1.0, top_k=0)
    out = model.generate(
        **enc,
        **decoding,
        repetition_penalty=1.0,
        num_return_sequences=k,
        max_new_tokens=max_new_tokens,
        pad_token_id=tok.pad_token_id,
    )
    prompt_len = enc.input_ids.shape[1]
    completion = out[:, prompt_len:]
    is_eos = torch.isin(completion, torch.tensor(_eos_ids(model, tok), device=device))
    after_eos = (is_eos.cumsum(dim=1) - is_eos.long()) > 0
    mask = ~after_eos
    texts = [
        tok.decode(row[keep], skip_special_tokens=True) for row, keep in zip(completion, mask)
    ]
    attention = torch.cat([enc.attention_mask.repeat_interleave(k, dim=0), mask.long()], dim=1)
    return Rollout(out, attention, mask, prompt_len, texts)


def logits_from(model, ids: torch.Tensor, attention: torch.Tensor, start: int) -> torch.Tensor:
    """Next-token logits that predict positions start, start+1, ... of `ids`.

    Vocabulary logits are by far the largest tensors in training, so the output
    head is applied only from `start` on, never to the prompt before it.
    """
    lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    body, head = getattr(lm, "model", None), getattr(lm, "lm_head", None)
    if body is not None and head is not None:
        hidden = body(input_ids=ids, attention_mask=attention).last_hidden_state
        return head(hidden[:, start - 1 : -1])
    # Unfamiliar architecture: fall back to full logits.
    return model(input_ids=ids, attention_mask=attention).logits[:, start - 1 : -1]


def completion_logprobs(
    model, rollout: Rollout, rows: torch.Tensor, temperature: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Teacher-forced log-probability of each completion token for the chosen rows.

    Returns (logp, mask), both [len(rows), L'] where L' is the longest real
    completion among these rows. Vocabulary logits are the largest tensors in
    the update, so they are computed only for completion positions and only as
    far as the longest completion, never for the prompt or trailing padding.
    """
    p = rollout.prompt_len
    mask = rollout.mask[rows]
    length = max(int(mask.sum(dim=1).max().item()), 1)
    mask = mask[:, :length]
    ids = rollout.sequences[rows, : p + length]
    attention = rollout.attention[rows, : p + length]
    tokens = ids[:, p:]

    logits = logits_from(model, ids, attention, p)
    return token_logprobs(logits, tokens, temperature), mask


def encode_answer(tok, task: RepairTask, answer: str) -> tuple[list[int], list[int]]:
    """Token ids of the prompt and of `answer` as the assistant's reply, with the
    end-of-turn marker the chat template puts after it."""
    messages = build_messages(task)
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(
        messages + [{"role": "assistant", "content": answer}], tokenize=False
    )
    if not full.startswith(prompt):
        raise ValueError("chat template does not extend the prompt with the answer")
    target = full[len(prompt):].rstrip("\n")
    return (
        tok(prompt, add_special_tokens=False).input_ids,
        tok(target, add_special_tokens=False).input_ids,
    )


def collate(examples: list[tuple[list[int], list[int]]], pad_id: int, device):
    """Right-pad (prompt, answer) pairs. Labels are -100 except on answer tokens."""
    width = max(len(p) + len(t) for p, t in examples)
    ids = torch.full((len(examples), width), pad_id, dtype=torch.long)
    labels = torch.full((len(examples), width), -100, dtype=torch.long)
    attention = torch.zeros((len(examples), width), dtype=torch.long)
    for i, (prompt, target) in enumerate(examples):
        n = len(prompt) + len(target)
        ids[i, :n] = torch.tensor(prompt + target)
        labels[i, len(prompt):n] = torch.tensor(target)
        attention[i, :n] = 1
    return ids.to(device), attention.to(device), labels.to(device)


def answer_logprob(model, examples: list[tuple[list[int], list[int]]], pad_id: int) -> torch.Tensor:
    """Total log-probability the model gives each answer, one value per example."""
    device = next(model.parameters()).device
    ids, attention, labels = collate(examples, pad_id, device)
    start = min(len(prompt) for prompt, _ in examples)
    labels = labels[:, start:]
    real = labels != -100
    logp = token_logprobs(logits_from(model, ids, attention, start), labels.clamp_min(0))
    return (logp * real).sum(dim=1)


def evaluate_policy(
    model,
    tok,
    tasks: list[RepairTask],
    *,
    batch_size: int = 16,
    max_new_tokens: int = 384,
    workers: int = 8,
) -> tuple[dict[str, float], list[Outcome], list[str]]:
    """Greedy decoding on every task: one attempt each."""
    was_training = model.training
    model.eval()
    texts: list[str] = []
    for start in range(0, len(tasks), batch_size):
        chunk = tasks[start : start + batch_size]
        texts += sample(
            model, tok, render_prompts(tok, chunk), greedy=True, max_new_tokens=max_new_tokens
        ).texts
    model.train(was_training)
    outcomes = score_batch(tasks, texts, workers=workers)
    return summarise(outcomes), outcomes, texts
