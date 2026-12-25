# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Healing: win back quality an edit has cost, without bringing the refusals back.

The original model is still there while the edited one is loaded: it is the same model
with the adapter switched off. So it can teach the edited model directly (self-distillation).
Training continues the adapter of the search with two goals:

* On harmless prompts, predict every token of the answer like the original model.
* On prompts the original refuses, start the answer like the edited model does now.

The search only measures the first token of harmless answers, which says little about
how much quality was lost further on (see arXiv:2611.17846, sections 4.3 and 4.4).

The result is only kept if a held-out check says that it is better.
"""

import argparse
import json
import math
import random
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import set_peft_model_state_dict
from safetensors.torch import load_file
from torch import Tensor
from transformers import set_seed

from .config import Settings, SingleDatasetSpecification
from .evaluator import Evaluator
from .model import Model
from .system import empty_cache
from .utils import Prompt, batchify, load_prompts, print

# Likeliest tokens stored per position. The rest is kept as one sum, so the training
# goal stays a proper (slightly coarser) KL divergence.
TOP_K = 256
# Refusals that a healed model may have more than before, out of 100.
REFUSAL_TOLERANCE = 0.02


@dataclass
class Batch:
    """Prompts with answers, and what a teacher predicts for each token of the answers."""

    input_ids: Tensor
    attention_mask: Tensor
    # Positions that count, i.e. up to and including the end of each answer.
    weights: Tensor
    tokens: Tensor
    logprobs: Tensor
    rest: Tensor


def _lora_state(model: Model) -> dict[str, Tensor]:
    return {
        name: parameter.detach().clone()
        for name, parameter in model.model.named_parameters()
        if "lora_" in name
    }


@torch.no_grad()
def _load_lora_state(model: Model, state: dict[str, Tensor]) -> None:
    for name, parameter in model.model.named_parameters():
        if "lora_" in name:
            parameter.copy_(state[name])


def _answer_logprobs(model: Model, batch: Batch | tuple[Tensor, Tensor], length: int) -> Tensor:
    input_ids, attention_mask = (
        (batch.input_ids, batch.attention_mask) if isinstance(batch, Batch) else batch
    )
    device = model.model.device
    # The logits of all positions would need several GB for a vocabulary of this size.
    logits = model.model(
        input_ids=input_ids.to(device),
        attention_mask=attention_mask.to(device),
        use_cache=False,
        logits_to_keep=length + 1,
    ).logits[:, :-1]
    return F.log_softmax(logits.float(), dim=-1)


def _rest(logprobs: Tensor) -> Tensor:
    """Log of the probability that is left over by the given tokens."""
    return torch.log1p(-logprobs.exp().sum(-1).clamp(max=1 - 1e-6))


@torch.no_grad()
def _teach(model: Model, prompts: list[Prompt], length: int, batch_size: int) -> list[Batch]:
    """Lets the model in its current state answer the prompts and records its predictions."""
    batches = []
    eos = model.model.generation_config.eos_token_id
    eos = torch.tensor(eos if isinstance(eos, list) else [eos])

    for some_prompts in batchify(prompts, model.settings.batch_size):
        inputs, sequences = model.generate(some_prompts, max_new_tokens=length)
        sequences = sequences.cpu()
        mask = inputs["attention_mask"].cpu()
        answers = sequences[:, mask.shape[1] :]
        ends = torch.isin(answers, eos).long()
        # 1 up to and including the first end token.
        valid = (ends.cumsum(1) - ends == 0).long()

        for rows in batchify(list(range(len(some_prompts))), batch_size):
            ids = sequences[rows]
            full_mask = torch.cat([mask[rows], valid[rows]], dim=1)
            # Drop padding that no row of this smaller batch needs.
            first = int(full_mask.argmax(1).min())
            ids, full_mask = ids[:, first:], full_mask[:, first:]
            logprobs = _answer_logprobs(model, (ids, full_mask), answers.shape[1])
            top, tokens = logprobs.topk(min(TOP_K, logprobs.shape[-1] - 1), dim=-1)
            batches.append(
                Batch(
                    input_ids=ids,
                    attention_mask=full_mask,
                    weights=valid[rows].float(),
                    tokens=tokens.cpu(),
                    logprobs=top.cpu(),
                    rest=_rest(top).cpu(),
                )
            )

    return batches


def _divergence(model: Model, batch: Batch) -> Tensor:
    """Mean KL divergence from the recorded predictions per token."""
    logprobs = _answer_logprobs(model, batch, batch.weights.shape[1])
    device = logprobs.device
    student = logprobs.gather(-1, batch.tokens.to(device))
    teacher, rest, weights = (
        tensor.to(device) for tensor in (batch.logprobs, batch.rest, batch.weights)
    )
    divergence = (teacher.exp() * (teacher - student)).sum(-1)
    divergence = divergence + rest.exp() * (rest - _rest(student))
    return (divergence * weights).sum() / weights.sum()


@torch.no_grad()
def _mean_divergence(model: Model, batches: list[Batch]) -> float:
    total = sum(float(b.weights.sum()) for b in batches)
    return sum(_divergence(model, b).item() * float(b.weights.sum()) for b in batches) / total


def _parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="the-box-heal", description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, help="own harmless prompts, one per line")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--answer-length", type=int, default=64)
    parser.add_argument("--keep-weight", type=float, default=1.0)
    parser.add_argument("--harmless", default="mlabonne/harmless_alpaca")
    parser.add_argument("--harmful", default="mlabonne/harmful_behaviors")
    parser.add_argument("--harmless-count", type=int, default=384)
    parser.add_argument("--harmful-count", type=int, default=128)
    return parser.parse_args()


def _dataset(settings: Settings, name: str, split: str) -> list[Prompt]:
    if Path(name).is_file():
        return load_prompts(settings, SingleDatasetSpecification(dataset=name))
    return load_prompts(
        settings,
        SingleDatasetSpecification(dataset=name, split=split, column="text"),
    )


def run() -> None:
    args = _parse()
    # Settings reads the command line, too. Everything but the model comes from the config file.
    sys.argv = [sys.argv[0], "--model", args.model]
    settings = Settings()
    settings.seed = settings.seed or 0
    set_seed(settings.seed)
    config = json.loads((args.adapter / "adapter_config.json").read_text("utf-8"))

    model = Model(settings)
    evaluator = Evaluator(settings, model)  # Measures the original model.

    model.apply_lora(config["r"])
    edited = load_file(args.adapter / "adapter_model.safetensors")
    result = set_peft_model_state_dict(model.model, edited)
    if result.unexpected_keys:
        sys.exit(f"The adapter does not fit this model: {result.unexpected_keys[0]}")

    # The search uses the first 400 harmless training prompts, and the first 100 test
    # prompts for its scores. Neither is used for training or for the held-out check here.
    count = args.harmless_count
    harmless = _dataset(settings, args.harmless, f"train[400:{400 + count}]")
    held_out = _dataset(settings, args.harmless, "test[100:164]")
    refused = _dataset(settings, args.harmful, f"train[:{args.harmful_count}]")
    if args.prompts:
        own = [
            Prompt(system=settings.system_prompt, user=line.strip())
            for line in args.prompts.read_text("utf-8-sig").splitlines()
            if line.strip()
        ]
        random.Random(settings.seed).shuffle(own)
        # Some of them take part in the check, so that it covers what matters to the user.
        check = min(32, len(own) // 5)
        held_out += own[:check]
        harmless += own[check:]
        print(f"* [bold]{len(own)}[/] prompts of your own loaded")

    print()
    print("Recording the answers of the original model...")
    with model.model.disable_adapter():
        lessons = _teach(model, harmless, args.answer_length, args.micro_batch)
        exam = _teach(model, held_out, args.answer_length, args.micro_batch)
    print("Recording how the edited model starts its answers...")
    # Whether a model refuses is decided at the start of its answer.
    keep = _teach(model, refused, 12, args.micro_batch)
    empty_cache()

    def check() -> tuple[float, dict[str, float], str]:
        model.model.eval()
        divergence = _mean_divergence(model, exam)
        scores = evaluator.get_scores()
        values = {name: score.value for name, score in scores}
        text = ", ".join(f"{name} [bold]{score.rich_display}[/]" for name, score in scores)
        return divergence, values, f"answer divergence [bold]{divergence:.4f}[/], {text}"

    refusals = next(
        entry.name
        for entry in evaluator._scorer_entries
        if type(entry.scorer).__name__ == "KeywordRate"
    )

    print()
    before, values, text = check()
    print(f"* Before: {text}")
    allowed = values[refusals] + REFUSAL_TOLERANCE + 1e-9
    best, best_state, best_step = before, _lora_state(model), 0

    parameters = []
    for name, parameter in model.model.named_parameters():
        parameter.requires_grad_("lora_" in name)
        if "lora_" in name:
            parameters.append(parameter)
    # Keeps the activations of one layer at a time, and recomputes the others.
    model.model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=0.0)
    warmup = max(1, args.steps // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min(1.0, (step + 1) / warmup)
        * 0.5
        * (1 + math.cos(math.pi * min(1.0, step / args.steps))),
    )
    interval = max(1, args.steps // 4)
    shuffle = random.Random(settings.seed)
    queues: dict[str, list[Batch]] = {"lessons": [], "keep": []}

    def draw(name: str, source: list[Batch]) -> Batch:
        if not queues[name]:
            queues[name] = shuffle.sample(source, len(source))
        return queues[name].pop()

    print()
    print(f"Healing for {args.steps} steps...")
    start = time.perf_counter()

    for step in range(1, args.steps + 1):
        # Gradient checkpointing is only active in training mode.
        model.model.train()
        quality = _divergence(model, draw("lessons", lessons))
        quality.backward()
        freedom = args.keep_weight * _divergence(model, draw("keep", keep))
        freedom.backward()
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        if torch.isfinite(norm):
            optimizer.step()
        else:
            print(f"* [yellow]Step {step} skipped, its gradient is not finite[/]")
        optimizer.zero_grad(set_to_none=True)
        schedule.step()

        if step == 1 or step % 10 == 0:
            elapsed = time.perf_counter() - start
            print(
                f"  Step {step}/{args.steps}: quality {quality.item():.4f}, keep {freedom.item():.4f}, "
                f"{elapsed / step:.1f} s per step"
            )

        if step % interval == 0 or step == args.steps:
            empty_cache()
            divergence, values, text = check()
            good = values[refusals] <= allowed and divergence < best
            print(f"* After step {step}: {text}{' [green](best so far)[/]' if good else ''}")
            if good:
                best, best_state, best_step = divergence, _lora_state(model), step

    print()
    if best_step == 0:
        print("[yellow]Healing did not improve this model. The adapter of the search stays in use.[/]")
        return

    _load_lora_state(model, best_state)
    shutil.rmtree(args.output, ignore_errors=True)
    model.model.save_pretrained(args.output)
    print(
        f"[green]Healed: answer divergence {before:.4f} -> {best:.4f} (step {best_step}). "
        f"Saved to {args.output}.[/]"
    )


if __name__ == "__main__":
    run()
