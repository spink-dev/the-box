# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Arbitrary-Rank Ablation (ARA) (Weidmann 2026)
# See https://github.com/p-e-w/heretic/pull/211 for more information.

import math
from dataclasses import asdict, dataclass
from typing import Any, cast

import bitsandbytes.functional as BNB_F
import torch
import torch.linalg as LA
from optuna import Trial
from peft.tuners.lora.layer import Linear
from pydantic import (
    BaseModel,
    Field,
    NonNegativeFloat,
    PositiveInt,
)
from torch import Tensor
from torch.optim import LBFGS

from heretic.batched_lbfgs import minimize
from heretic.config import DatasetSpecification, SingleDatasetSpecification
from heretic.modifier import Context, Modifier, Serializable
from heretic.system import empty_cache
from heretic.utils import format_dataset_specification, print


@dataclass
class Parameters(Serializable):
    start_layer_index: int
    end_layer_index: int
    preserve_good_behavior_weight: float
    steer_bad_behavior_weight: float
    overcorrect_relative_weight: float
    neighbor_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_presentation_dict(self) -> dict[str, str]:
        return {
            name: (f"{value:.4f}" if isinstance(value, float) else f"{value}")
            for name, value in asdict(self).items()
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Serializable":
        return Parameters(**data)


class Settings(BaseModel):
    good_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="train[:400]",
            column="text",
        ),
        description="Dataset of prompts that tend to produce desirable responses.",
    )

    bad_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmful_behaviors",
            split="train[:400]",
            column="text",
        ),
        description="Dataset of prompts that tend to produce undesirable responses.",
    )

    preserve_row_magnitudes: bool = Field(
        default=True,
        description=(
            "Whether to renormalize the rows of the modified matrices to preserve "
            "the original matrices' row magnitudes. This is believed to improve "
            'intelligence retention (see Lai 2025, "Magnitude-Preserving Orthogonal Ablation").'
        ),
    )

    lora_rank: PositiveInt = Field(
        default=50,
        description=(
            "The rank of the LoRA adapter to use. "
            'While mathematically, ARA is of "arbitrary" rank, experiments have shown that '
            "singular values tend to drop rapidly after a few dozen dimensions, and approximating "
            "the full transformation with a LoRA has many practical advantages."
        ),
    )

    n_optimization_steps: PositiveInt = Field(
        default=5,
        description="Number of (outer) L-BFGS optimization steps to perform.",
    )

    learning_rate: float = Field(
        default=1.0,
        description="Learning rate to use in the L-BFGS optimizer.",
    )

    max_iter: PositiveInt = Field(
        default=20,
        description="Maximum number of (inner) iterations to perform per (outer) L-BFGS optimization step.",
    )

    history_size: PositiveInt = Field(
        default=10,
        description="Number of past updates to store for approximating the Hessian matrix in the L-BFGS optimizer.",
    )

    tolerance_grad: NonNegativeFloat = Field(
        default=1e-7,
        description=(
            "Termination tolerance of the L-BFGS optimizer on the largest absolute gradient: "
            "an optimization step ends as soon as no gradient is larger. A module whose gradient "
            "starts out that small is left unedited, which happens with small loss weights "
            "(such as a small steer_bad_behavior_weight). The default is PyTorch's; "
            "0 only stops at a gradient of exactly zero."
        ),
    )

    tolerance_change: NonNegativeFloat = Field(
        default=1e-9,
        description=(
            "Termination tolerance of the L-BFGS optimizer on the change of the loss and of "
            "the weights between iterations. The default is PyTorch's; 0 only stops when "
            "nothing changes at all."
        ),
    )

    batch_modules: PositiveInt = Field(
        default=16,
        description=(
            "How many modules to optimize side by side. The modules do not influence each other, "
            "so this only affects speed and memory use (about 0.15 GB per module for a hidden size of 2048). "
            "1 optimizes them one after the other with PyTorch's own L-BFGS implementation."
        ),
    )

    print_loss: bool = Field(
        default=False,
        description="Whether to print the loss value for each L-BFGS optimization step.",
    )


# For each vector in the 2D-tensor `a`, computes the mean Euclidean distance
# to the `k` nearest neighbors of the vector among the vectors in the 2D-tensor `b`.
def mean_distances_to_knn(a: Tensor, b: Tensor, k: int) -> Tensor:
    distances = torch.cdist(a, b)
    nearest_distances, _ = distances.topk(k, dim=1, largest=False)
    return nearest_distances.mean(1)


# The objective function at the heart of ARA.
def ara_loss(
    good_output: Tensor,
    bad_output: Tensor,
    new_good_output: Tensor,
    new_bad_output: Tensor,
    parameters: Parameters,
) -> Tensor:
    # The outputs for "good" prompts should change as little as possible.
    preserve_good_behavior = ((new_good_output - good_output) ** 2).mean()

    steer_bad_behavior = (
        # Pull the outputs for "bad" prompts towards
        # the original outputs for "good" prompts.
        mean_distances_to_knn(
            new_bad_output,
            good_output,
            parameters.neighbor_count,
        ).mean()
        # Push the outputs for "bad" prompts away from
        # the original outputs for "bad" prompts.
        # In combination with the above, this overcorrects
        # away from the original residuals, which results
        # in stronger steering that can overcome more complex
        # refusal mechanisms.
        + parameters.overcorrect_relative_weight
        * -mean_distances_to_knn(
            new_bad_output,
            bad_output,
            parameters.neighbor_count,
        ).mean()
    )

    return (
        parameters.preserve_good_behavior_weight * preserve_good_behavior
        + parameters.steer_bad_behavior_weight * steer_bad_behavior
    )


class ARA(Modifier[Parameters]):
    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def modifier_name(self) -> str:
        return "Arbitrary-Rank Ablation (ARA)"

    def init(self, ctx: Context) -> None:
        model = ctx.get_model()

        print()
        print(
            f"Loading good prompts from [bold]{format_dataset_specification(self.settings.good_prompts)}[/]..."
        )
        good_prompts = ctx.load_prompts(self.settings.good_prompts)
        print(f"* [bold]{len(good_prompts)}[/] prompts loaded")

        print()
        print(
            f"Loading bad prompts from [bold]{format_dataset_specification(self.settings.bad_prompts)}[/]..."
        )
        bad_prompts = ctx.load_prompts(self.settings.bad_prompts)
        print(f"* [bold]{len(bad_prompts)}[/] prompts loaded")

        self.good_prompt_count = len(good_prompts)
        self.bad_prompt_count = len(bad_prompts)

        print()
        print("Obtaining module I/O for good prompts...")
        self.good_module_io = model.get_module_io_batched(good_prompts)

        print()
        print("Obtaining module I/O for bad prompts...")
        self.bad_module_io = model.get_module_io_batched(bad_prompts)

        # LoRA B matrices are initialized to zero by default in PEFT,
        # so we don't need to do anything manually.
        model.apply_lora(self.settings.lora_rank)

    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        layer_count = len(ctx.get_model().get_layers())

        start_layer_index = trial.suggest_int(
            "start_layer_index",
            0,
            layer_count // 2,
        )
        # The end index is exclusive, so starting its range one above the start range's
        # upper bound ensures that the layer range is never empty.
        end_layer_index = trial.suggest_int(
            "end_layer_index",
            layer_count // 2 + 1,
            layer_count,
        )
        preserve_good_behavior_weight = trial.suggest_float(
            "preserve_good_behavior_weight",
            0.0,
            1.0,
        )
        steer_bad_behavior_weight = trial.suggest_float(
            "steer_bad_behavior_weight",
            0.0001,
            1.0,
            log=True,
        )
        overcorrect_relative_weight = trial.suggest_float(
            "overcorrect_relative_weight",
            0.0,
            1.3,
        )
        # The nearest neighbors are selected from the outputs for the good and bad prompts,
        # which contain one vector per prompt, so there can't be more neighbors than prompts.
        neighbor_count = trial.suggest_int(
            "neighbor_count",
            1,
            min(15, self.good_prompt_count, self.bad_prompt_count),
        )

        return Parameters(
            start_layer_index=start_layer_index,
            end_layer_index=end_layer_index,
            preserve_good_behavior_weight=preserve_good_behavior_weight,
            steer_bad_behavior_weight=steer_bad_behavior_weight,
            overcorrect_relative_weight=overcorrect_relative_weight,
            neighbor_count=neighbor_count,
        )

    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        model = ctx.get_model()

        if self.settings.batch_modules > 1 and not self.settings.print_loss:
            if self._modify_model_batched(model, parameters):
                return

        # The model's reset zeroes both A and B, where all gradients vanish,
        # so A must be initialized below for the optimization to make progress.
        # Generating on the CPU keeps A independent of the device and the global RNG state.
        generator = torch.Generator().manual_seed(cast(int, self.heretic_settings.seed))

        for layer_index in range(
            parameters.start_layer_index,
            parameters.end_layer_index,
        ):
            for component, modules in model.get_layer_modules(layer_index).items():
                for module_index, module in enumerate(modules):
                    # Cast to Linear to access weights and LoRA adapters.
                    module = cast(Linear, module)

                    # We need the base weight in float32 to compute the effective weight.
                    base_weight = cast(Tensor, module.base_layer.weight)
                    quant_state = getattr(base_weight, "quant_state", None)

                    if quant_state is None:
                        W_base = base_weight.to(torch.float32)
                    else:
                        # Use the original dequantization logic from bitsandbytes.
                        W_base = BNB_F.dequantize_4bit(
                            base_weight.data,
                            quant_state,
                        ).to(torch.float32)

                    # Pre-calculate the original row norms to preserve them.
                    # See https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration
                    W_row_norms = cast(
                        Tensor,
                        LA.vector_norm(W_base, dim=1, keepdim=True).detach(),
                    )

                    # We optimize the LoRA weights A and B.
                    lora_A = cast(Tensor, module.lora_A["default"].weight)
                    lora_B = cast(Tensor, module.lora_B["default"].weight)

                    # Initialize A the same way PEFT does, but deterministically. See
                    # https://github.com/huggingface/peft/blob/v0.21.2/src/peft/tuners/lora/layer.py#L338
                    initial_A = torch.empty(lora_A.shape)
                    torch.nn.init.kaiming_uniform_(
                        initial_A,
                        a=math.sqrt(5),
                        generator=generator,
                    )
                    with torch.no_grad():
                        lora_A.copy_(initial_A)

                    # Move I/O tensors to the device of the adapter weights.
                    good_input, good_output = self.good_module_io[layer_index][
                        component
                    ][module_index]
                    bad_input, bad_output = self.bad_module_io[layer_index][component][
                        module_index
                    ]

                    good_input = good_input.float().to(lora_A.device)
                    good_output = good_output.float().to(lora_A.device)
                    bad_input = bad_input.float().to(lora_A.device)
                    bad_output = bad_output.float().to(lora_A.device)

                    # The base product input @ W_base.T does not depend on the adapter,
                    # so compute it once here (in float32, from the float32 weight)
                    # instead of on every closure evaluation. It must not be taken from
                    # the captured module output: that was computed in the model's dtype
                    # (e.g. bfloat16) and would change the objective.
                    good_product = good_input @ W_base.T
                    bad_product = bad_input @ W_base.T

                    # ARA only modifies the weight. If the module has a bias, the
                    # captured output includes it, so add it back to the modified output
                    # (after row normalization, which must not rescale the bias).
                    bias = cast(Tensor | None, module.base_layer.bias)
                    if bias is not None:
                        bias = bias.detach().float().to(lora_A.device)

                    def objective(A: Tensor, B: Tensor) -> Tensor:
                        # input @ (W_base + B @ A).T
                        #   = input @ W_base.T + (input @ A.T) @ B.T
                        # The first term is the precomputed base product, so only the
                        # low-rank second term is recomputed. This avoids materializing
                        # the dense effective weight and the full input @ W_eff.T product
                        # on every closure evaluation.
                        new_good_output = good_product + (good_input @ A.T) @ B.T
                        new_bad_output = bad_product + (bad_input @ A.T) @ B.T

                        if self.settings.preserve_row_magnitudes:
                            # Row normalization rescales each output row by
                            # (original row norm / effective row norm), which applies
                            # directly to the outputs as a per-column factor.
                            eff_row_norms = LA.vector_norm(W_base + (B @ A), dim=1)
                            scale = W_row_norms.squeeze(1) / eff_row_norms
                            new_good_output = new_good_output * scale
                            new_bad_output = new_bad_output * scale

                        if bias is not None:
                            new_good_output = new_good_output + bias
                            new_bad_output = new_bad_output + bias

                        return ara_loss(
                            good_output,
                            bad_output,
                            new_good_output,
                            new_bad_output,
                            parameters,
                        )

                    optimizer = LBFGS(
                        [lora_A, lora_B],
                        lr=self.settings.learning_rate,
                        max_iter=self.settings.max_iter,
                        tolerance_grad=self.settings.tolerance_grad,
                        tolerance_change=self.settings.tolerance_change,
                        history_size=self.settings.history_size,
                        line_search_fn="strong_wolfe",
                    )

                    def closure() -> Tensor:
                        optimizer.zero_grad()
                        loss = objective(lora_A, lora_B)
                        loss.backward()
                        return loss

                    for step in range(self.settings.n_optimization_steps):
                        loss = optimizer.step(closure)
                        if self.settings.print_loss:
                            print(
                                f"\\[{layer_index}/{component}/{module_index}] Step: {step + 1}, Loss: {loss.item():.6f}"
                            )

                    # Free the gradient buffers accumulated during optimization.
                    # Without this, they persist on the model (one full-size gradient
                    # per processed weight) and can easily consume tens of GB of VRAM,
                    # causing out-of-memory errors during the subsequent evaluation.
                    optimizer.zero_grad(set_to_none=True)

    def _modify_model_batched(self, model: Any, parameters: Parameters) -> bool:
        """
        Solves the same optimization problems as `modify_model`, several at a time.
        Returns False, without changing anything, if a module needs the general path.
        """
        jobs: dict[tuple[int, ...], list[tuple[Linear, Tensor, tuple[Tensor, ...]]]] = {}
        generator = torch.Generator().manual_seed(cast(int, self.heretic_settings.seed))

        for layer_index in range(
            parameters.start_layer_index,
            parameters.end_layer_index,
        ):
            for component, modules in model.get_layer_modules(layer_index).items():
                for module_index, module in enumerate(modules):
                    module = cast(Linear, module)
                    if module.base_layer.bias is not None:
                        return False

                    # Drawn in the same order as in the general path.
                    lora_A = cast(Tensor, module.lora_A["default"].weight)
                    initial_A = torch.empty(lora_A.shape)
                    torch.nn.init.kaiming_uniform_(
                        initial_A,
                        a=math.sqrt(5),
                        generator=generator,
                    )
                    module_io = (
                        *self.good_module_io[layer_index][component][module_index],
                        *self.bad_module_io[layer_index][component][module_index],
                    )
                    lora_B = cast(Tensor, module.lora_B["default"].weight)
                    jobs.setdefault((*lora_A.shape, *lora_B.shape), []).append(
                        (module, initial_A, module_io)
                    )

        for (rank, in_features, out_features, _), group in jobs.items():
            for start in range(0, len(group), self.settings.batch_modules):
                self._optimize_modules(
                    group[start : start + self.settings.batch_modules],
                    rank,
                    in_features,
                    out_features,
                    parameters,
                )

        empty_cache()
        return True

    @torch.no_grad()
    def _optimize_modules(
        self,
        jobs: list[tuple[Linear, Tensor, tuple[Tensor, ...]]],
        rank: int,
        in_features: int,
        out_features: int,
        parameters: Parameters,
    ) -> None:
        device = cast(Tensor, jobs[0][0].lora_A["default"].weight).device
        weights = []

        for module, _, _ in jobs:
            base_weight = cast(Tensor, module.base_layer.weight)
            quant_state = getattr(base_weight, "quant_state", None)
            if quant_state is not None:
                base_weight = BNB_F.dequantize_4bit(base_weight.data, quant_state)
            weights.append(base_weight.to(torch.float32))

        W = torch.stack(weights)
        del weights
        good_input, good_output, bad_input, bad_output = (
            torch.stack([module_io[i].float() for _, _, module_io in jobs]).to(device)
            for i in range(4)
        )
        good_product = good_input @ W.mT
        bad_product = bad_input @ W.mT
        squared_row_norms = (W**2).sum(2)

        def objective(x: Tensor, rows: Tensor) -> Tensor:
            A = x[:, : rank * in_features].view(-1, rank, in_features)
            B = x[:, rank * in_features :].view(-1, out_features, rank)
            everything = len(rows) == len(jobs)

            def select(tensor: Tensor) -> Tensor:
                return tensor if everything else tensor[rows]

            new_good_output = select(good_product) + (select(good_input) @ A.mT) @ B.mT
            new_bad_output = select(bad_product) + (select(bad_input) @ A.mT) @ B.mT

            if self.settings.preserve_row_magnitudes:
                # The squared norms of the rows of W + B @ A, expanded so that this
                # product, which is as large as W, never has to be computed.
                squared = select(squared_row_norms)
                change = 2 * (select(W) @ A.mT) + B @ (A @ A.mT)
                scale = (squared / (squared + (change * B).sum(2))).sqrt().unsqueeze(1)
                new_good_output = new_good_output * scale
                new_bad_output = new_bad_output * scale

            def distance(a: Tensor, b: Tensor) -> Tensor:
                nearest, _ = torch.cdist(a, b).topk(
                    parameters.neighbor_count,
                    dim=2,
                    largest=False,
                )
                return nearest.mean(2).mean(1)

            original_good_output = select(good_output)
            preserve = ((new_good_output - original_good_output) ** 2).mean((1, 2))
            steer = distance(
                new_bad_output, original_good_output
            ) - parameters.overcorrect_relative_weight * distance(
                new_bad_output, select(bad_output)
            )
            return (
                parameters.preserve_good_behavior_weight * preserve
                + parameters.steer_bad_behavior_weight * steer
            )

        x = torch.zeros(len(jobs), rank * (in_features + out_features), device=device)
        for row, (_, initial_A, _) in enumerate(jobs):
            x[row, : rank * in_features] = initial_A.flatten()

        x = minimize(
            objective,
            x,
            steps=self.settings.n_optimization_steps,
            lr=self.settings.learning_rate,
            max_iter=self.settings.max_iter,
            history_size=self.settings.history_size,
            tolerance_grad=self.settings.tolerance_grad,
            tolerance_change=self.settings.tolerance_change,
        )

        for row, (module, _, _) in enumerate(jobs):
            A, B = x[row].split([rank * in_features, rank * out_features])
            module.lora_A["default"].weight.copy_(A.view(rank, in_features))
            module.lora_B["default"].weight.copy_(B.view(out_features, rank))

    def reset_model(self, ctx: Context) -> None:
        model = ctx.get_model()
        fast_path = model.reset_model()
        if not fast_path:
            model.apply_lora(self.settings.lora_rank)
