"""
Utility functions for applying LoRA to GCC/GIN models.
"""

import torch
import torch.nn as nn
from .lora import LoRALinear, apply_lora_to_linear, print_lora_stats


def apply_lora_to_gin_mlp(model, rank=4, lora_alpha=1.0, lora_dropout=0.05, target_layers=None):
    """
    Apply LoRA to GIN MLP Linear layers in the trainable_copy encoder.

    Args:
        model: GCC_GraphControl model
        rank: LoRA rank (default: 4)
        lora_alpha: LoRA scaling factor (default: 1.0)
        lora_dropout: Dropout on LoRA path (default: 0.05)
        target_layers: List of GIN layer indices to target (default: None = all layers)

    Returns:
        model: Modified model with LoRA applied
    """
    if not hasattr(model, 'trainable_copy'):
        print("[LoRA] Warning: Model has no trainable_copy, skipping LoRA")
        return model

    # Access GIN layers in trainable_copy
    if not hasattr(model.trainable_copy, 'gnn'):
        print("[LoRA] Warning: trainable_copy has no gnn attribute, skipping LoRA")
        return model

    gin_model = model.trainable_copy.gnn  # UnsupervisedGIN

    if not hasattr(gin_model, 'ginlayers'):
        print("[LoRA] Warning: GIN has no ginlayers, skipping LoRA")
        return model

    num_gin_layers = len(gin_model.ginlayers)

    # Default: apply to all layers
    if target_layers is None:
        target_layers = list(range(num_gin_layers))

    print(f"[LoRA] Applying LoRA to GIN MLP layers (rank={rank}, alpha={lora_alpha})")
    print(f"[LoRA] Target GIN layers: {target_layers} (out of {num_gin_layers} total)")

    lora_count = 0

    for layer_idx in target_layers:
        if layer_idx >= num_gin_layers:
            print(f"[LoRA] Warning: Layer {layer_idx} out of range, skipping")
            continue

        # Access GINConv -> ApplyNodeFunc -> MLP -> linears
        gin_conv = gin_model.ginlayers[layer_idx]

        # GINConv structure: nn (which is ApplyNodeFunc)
        if not hasattr(gin_conv, 'nn'):
            print(f"[LoRA] Warning: GINConv layer {layer_idx} has no 'nn', skipping")
            continue

        apply_node_func = gin_conv.nn  # ApplyNodeFunc

        if not hasattr(apply_node_func, 'mlp'):
            print(f"[LoRA] Warning: ApplyNodeFunc layer {layer_idx} has no 'mlp', skipping")
            continue

        mlp = apply_node_func.mlp  # MLP

        # MLP has self.linears (ModuleList) or self.linear (single layer)
        if hasattr(mlp, 'linears'):
            # Multi-layer MLP
            for linear_idx, linear_layer in enumerate(mlp.linears):
                if isinstance(linear_layer, nn.Linear):
                    # Replace with LoRA Linear
                    lora_layer = apply_lora_to_linear(
                        linear_layer,
                        rank=rank,
                        lora_alpha=lora_alpha,
                        lora_dropout=lora_dropout,
                    )
                    mlp.linears[linear_idx] = lora_layer
                    lora_count += 1
                    print(f"  [LoRA] Applied to GIN[{layer_idx}].MLP.linear[{linear_idx}]")

        elif hasattr(mlp, 'linear'):
            # Single-layer MLP
            if isinstance(mlp.linear, nn.Linear):
                lora_layer = apply_lora_to_linear(
                    mlp.linear,
                    rank=rank,
                    lora_alpha=lora_alpha,
                    lora_dropout=lora_dropout,
                )
                mlp.linear = lora_layer
                lora_count += 1
                print(f"  [LoRA] Applied to GIN[{layer_idx}].MLP.linear")

    print(f"[LoRA] Total LoRA layers applied: {lora_count}")

    return model


def freeze_base_enable_condition(model):
    """
    Phase-1: Freeze base encoder, enable condition path (gates, zero-mlp, classifier).

    Args:
        model: GCC_GraphControl model
    """
    print("[Phase-1] Freezing base encoder, enabling condition path")

    for name, param in model.named_parameters():
        if 'encoder' in name and 'lora_' not in name:
            # Freeze base encoder (except LoRA params)
            param.requires_grad = False
        elif 'trainable_copy' in name and 'lora_' in name:
            # LoRA params in trainable_copy should be frozen in Phase-1
            param.requires_grad = False
        else:
            # Enable condition path: gates, zero_conv, classifier
            param.requires_grad = True

    # Print stats
    print_lora_stats(model, phase="Phase-1")


def enable_lora(model):
    """
    Phase-2: Enable LoRA parameters in trainable_copy, keep base frozen.

    Args:
        model: GCC_GraphControl model
    """
    print("[Phase-2] Enabling LoRA parameters")

    for name, param in model.named_parameters():
        if 'lora_' in name and 'trainable_copy' in name:
            # Enable LoRA params in trainable_copy
            param.requires_grad = True
        elif 'encoder' in name:
            # Keep base encoder frozen
            param.requires_grad = False
        # Other params (gates, zero_conv, classifier) remain as is

    # Print stats
    print_lora_stats(model, phase="Phase-2")


def collect_lora_regularization(model):
    """
    Collect LoRA regularization term: sum of ||ΔW||_F^2 for all LoRA layers.

    Args:
        model: Model with LoRA layers

    Returns:
        lora_reg: Scalar tensor (regularization loss)
    """
    lora_reg = 0.0

    for module in model.modules():
        if isinstance(module, LoRALinear):
            lora_reg += module.get_lora_norm()

    return lora_reg if isinstance(lora_reg, torch.Tensor) else torch.tensor(0.0)
