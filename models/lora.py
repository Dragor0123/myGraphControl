"""
Module 4: LoRA (Low-Rank Adaptation) for Trust-Region Tuning

Implements LoRA layers for efficient fine-tuning of GNN models.
Based on "LoRA: Low-Rank Adaptation of Large Language Models" (Hu et al., 2021)

Key features:
- Low-rank decomposition: W + ΔW = W + BA (rank r << d)
- Freeze base weights W, only train LoRA matrices B, A
- Merge back into original weights for inference
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class LoRALinear(nn.Module):
    """
    Linear layer with LoRA adaptation.

    Forward: y = Wx + BAx = (W + BA)x
    where:
    - W: frozen base weights [out_dim, in_dim]
    - B: trainable low-rank matrix [out_dim, rank]
    - A: trainable low-rank matrix [rank, in_dim]
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 4,
        lora_alpha: float = 1.0,
        lora_dropout: float = 0.0,
        merge_weights: bool = False,
        base_layer: nn.Linear = None,
    ):
        """
        Args:
            in_features: Input dimension
            out_features: Output dimension
            rank: LoRA rank (default: 4)
            lora_alpha: LoRA scaling factor (default: 1.0)
            lora_dropout: Dropout on LoRA path (default: 0.0)
            merge_weights: Whether to merge LoRA weights into base (default: False)
            base_layer: Existing Linear layer to wrap (default: None, creates new)
        """
        super(LoRALinear, self).__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / rank  # Scaling factor for LoRA output
        self.merged = False
        self.merge_weights = merge_weights

        # Base linear layer (frozen)
        if base_layer is not None:
            self.base_layer = base_layer
            # Freeze base layer
            for param in self.base_layer.parameters():
                param.requires_grad = False
        else:
            self.base_layer = nn.Linear(in_features, out_features, bias=True)
            # Freeze after initialization
            for param in self.base_layer.parameters():
                param.requires_grad = False

        # Dropout for LoRA path
        self.lora_dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0.0 else nn.Identity()

        # LoRA matrices (on same device as base layer)
        device = next(self.base_layer.parameters()).device if base_layer is not None else 'cpu'
        self.lora_A = nn.Parameter(torch.zeros(rank, in_features, device=device))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank, device=device))

        # Initialize LoRA weights
        self.reset_lora_parameters()

    def reset_lora_parameters(self):
        """Initialize LoRA matrices using Kaiming uniform (same as PyTorch Linear)"""
        # Initialize A with Kaiming uniform
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # Initialize B to zero (so initially ΔW = BA = 0)
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: y = Wx + (scaling * B @ A @ x)

        Args:
            x: Input tensor [batch_size, in_features]

        Returns:
            Output tensor [batch_size, out_features]
        """
        # Base forward (frozen)
        result = self.base_layer(x)

        # LoRA forward (trainable)
        if not self.merged:
            # Compute LoRA path: B @ (A @ x)
            lora_out = self.lora_dropout(x) @ self.lora_A.t()  # [batch, rank]
            lora_out = lora_out @ self.lora_B.t()  # [batch, out_features]
            result = result + lora_out * self.scaling

        return result

    def merge_lora_weights(self):
        """Merge LoRA weights into base layer for inference (optional)"""
        if not self.merged:
            # Compute ΔW = B @ A
            delta_w = self.lora_B @ self.lora_A  # [out_features, in_features]
            # Merge: W' = W + scaling * ΔW
            self.base_layer.weight.data += delta_w * self.scaling
            self.merged = True

    def unmerge_lora_weights(self):
        """Unmerge LoRA weights from base layer"""
        if self.merged:
            delta_w = self.lora_B @ self.lora_A
            self.base_layer.weight.data -= delta_w * self.scaling
            self.merged = False

    def get_lora_params(self):
        """Return LoRA parameters for optimizer"""
        return [self.lora_A, self.lora_B]

    def get_lora_norm(self):
        """Compute Frobenius norm of LoRA weights for regularization"""
        # ||ΔW||_F^2 = ||BA||_F^2
        delta_w = self.lora_B @ self.lora_A
        return torch.norm(delta_w, p='fro') ** 2


def apply_lora_to_linear(
    layer: nn.Linear,
    rank: int = 4,
    lora_alpha: float = 1.0,
    lora_dropout: float = 0.0,
) -> LoRALinear:
    """
    Wrap an existing Linear layer with LoRA.

    Args:
        layer: Existing nn.Linear layer
        rank: LoRA rank
        lora_alpha: LoRA scaling factor
        lora_dropout: Dropout probability

    Returns:
        LoRALinear layer wrapping the original
    """
    return LoRALinear(
        in_features=layer.in_features,
        out_features=layer.out_features,
        rank=rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        base_layer=layer,
    )


def count_lora_parameters(model):
    """
    Count LoRA parameters in a model.

    Returns:
        tuple: (lora_params, total_params, lora_percentage)
    """
    lora_params = 0
    total_params = 0

    for name, param in model.named_parameters():
        total_params += param.numel()
        if 'lora_' in name and param.requires_grad:
            lora_params += param.numel()

    lora_percentage = 100.0 * lora_params / total_params if total_params > 0 else 0.0

    return lora_params, total_params, lora_percentage


def print_lora_stats(model, phase=""):
    """Print LoRA parameter statistics"""
    lora_params, total_params, lora_pct = count_lora_parameters(model)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    trainable_pct = 100.0 * trainable_params / total_params if total_params > 0 else 0.0

    print(f"[{phase}] Parameter Statistics:")
    print(f"  Total params:      {total_params:,}")
    print(f"  Trainable params:  {trainable_params:,} ({trainable_pct:.2f}%)")
    print(f"  LoRA params:       {lora_params:,} ({lora_pct:.2f}%)")
