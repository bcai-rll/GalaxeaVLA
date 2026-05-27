from __future__ import annotations

import math
from typing import Iterable, Sequence

import torch
import torch.nn.functional as F
from torch import nn


DEFAULT_VISION_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "out_proj",
    "fc1",
    "fc2",
)
DEFAULT_PROJECTOR_TARGET_MODULES = (
    "linear",
    "proj",
)
DEFAULT_VLM_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
DEFAULT_ACTION_TARGET_MODULES = DEFAULT_VLM_TARGET_MODULES


class LoRALinear(nn.Module):
    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int,
        alpha: float,
        dropout: float,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")

        self.base_layer = base_layer
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.lora_A = nn.Parameter(
            torch.empty(rank, base_layer.in_features, dtype=base_layer.weight.dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base_layer.out_features, rank, dtype=base_layer.weight.dtype)
        )

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        self.base_layer.weight.requires_grad = False
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad = False

    @property
    def weight(self) -> torch.nn.Parameter:
        return self.base_layer.weight

    @property
    def bias(self) -> torch.nn.Parameter | None:
        return self.base_layer.bias

    @property
    def in_features(self) -> int:
        return self.base_layer.in_features

    @property
    def out_features(self) -> int:
        return self.base_layer.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        lora_out = F.linear(self.lora_dropout(x), self.lora_A)
        lora_out = F.linear(lora_out, self.lora_B)
        return base_out + lora_out * self.scaling

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, alpha={self.alpha}"
        )


def inject_lora_linear_modules(
    module: nn.Module,
    target_module_names: Sequence[str] | Iterable[str],
    rank: int,
    alpha: float,
    dropout: float,
) -> int:
    target_names = set(target_module_names)
    replaced = 0

    for child_name, child in module.named_children():
        if isinstance(child, LoRALinear):
            continue
        if isinstance(child, nn.Linear) and child_name in target_names:
            setattr(
                module,
                child_name,
                LoRALinear(
                    base_layer=child,
                    rank=rank,
                    alpha=alpha,
                    dropout=dropout,
                ),
            )
            replaced += 1
            continue
        replaced += inject_lora_linear_modules(
            module=child,
            target_module_names=target_names,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
        )

    return replaced


def format_trainable_parameter_stats(module: nn.Module) -> str:
    total_params = sum(param.numel() for param in module.parameters())
    trainable_params = sum(param.numel() for param in module.parameters() if param.requires_grad)
    trainable_ratio = 0.0 if total_params == 0 else 100.0 * trainable_params / total_params
    return (
        f"Trainable parameters: {trainable_params:,} / {total_params:,} "
        f"({trainable_ratio:.2f}%)"
    )
