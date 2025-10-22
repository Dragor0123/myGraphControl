"""
Module 5: Stabilization Losses

Implements composite loss for stable control-tuning:
- L_cls: Classification loss (CrossEntropy)
- L_cons: Consistency loss (prevent deviation from base)
- L_spec: Spectral alignment loss (match band energies)
- L_lora: LoRA regularization (already in Module 4)

Reference: CLAUDE.md Section 5
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpecControlLoss(nn.Module):
    """
    Composite loss for Spec-Control training.

    L_total = L_cls + λ_cons * L_cons + λ_spec * L_spec

    where:
    - L_cons: ||stopgrad(Z_base) - Z_control||^2 / N
    - L_spec: Σ_b (Ê_b^base - Ê_b^cond)^2 (with EMA smoothing)
    """

    def __init__(
        self,
        lambda_cons=0.1,
        lambda_spec=1e-3,
        lambda_lora=1e-4,
        ema_tau=0.9,
        enable_cons=True,
        enable_spec=True,
        enable_lora=True,
    ):
        """
        Args:
            lambda_cons: Consistency loss weight (default: 0.1)
            lambda_spec: Spectral alignment loss weight (default: 1e-3)
            lambda_lora: LoRA regularization weight (default: 1e-4)
            ema_tau: EMA momentum for band energies (default: 0.9)
            enable_cons: Enable consistency loss (default: True)
            enable_spec: Enable spectral loss (default: True)
            enable_lora: Enable LoRA regularization (default: True)
        """
        super(SpecControlLoss, self).__init__()

        self.lambda_cons = lambda_cons
        self.lambda_spec = lambda_spec
        self.lambda_lora = lambda_lora
        self.ema_tau = ema_tau
        self.enable_cons = enable_cons
        self.enable_spec = enable_spec
        self.enable_lora = enable_lora

        # EMA for band energies (initialize on first forward)
        self.register_buffer('E_ema_base', None)
        self.register_buffer('E_ema_cond', None)

    def consistency_loss(self, Z_base, Z_control):
        """
        Consistency loss: prevent controlled output from deviating too much from base.

        L_cons = ||stopgrad(Z_base) - Z_control||^2 / N

        Args:
            Z_base: Base model predictions [batch_size, num_classes]
            Z_control: Controlled model predictions [batch_size, num_classes]

        Returns:
            loss: Scalar tensor
        """
        # Stop gradient on base predictions
        Z_base_sg = Z_base.detach()

        # MSE between base and control
        loss = F.mse_loss(Z_control, Z_base_sg)

        return loss

    def spectral_loss(self, Z_base, Z_control, L_base, L_cond, band_filters, lambda_max=None):
        """
        Spectral alignment loss: match band energies between base and condition graphs.

        E_b = ||g_b(L) Z||_F^2 / d  (dimension-normalized)
        L_spec = Σ_b (Ê_b^base - Ê_b^cond)^2  (using EMA)

        Args:
            Z_base: Base predictions [N, num_classes]
            Z_control: Control predictions [N, num_classes]
            L_base: Base Laplacian [N, N] (identity in current impl)
            L_cond: Condition Laplacian [N, N]
            band_filters: Dict with keys 'low', 'mid', 'high' → Chebyshev coefficients
            lambda_max: Max eigenvalue for scaling (default: None = 2.0)

        Returns:
            loss: Scalar tensor
            E_dict: Dict with individual band energies for logging
        """
        from models.filters import chebyshev_recurrence, scale_laplacian

        N, d = Z_base.shape
        device = Z_base.device

        # Scale Laplacians to [-1, 1] for Chebyshev
        L_base_scaled = scale_laplacian(L_base, lambda_max)
        L_cond_scaled = scale_laplacian(L_cond, lambda_max)

        # Compute band energies
        E_base_list = []
        E_cond_list = []

        for band_name in ['low', 'mid', 'high']:
            if band_name not in band_filters:
                continue

            coeffs = band_filters[band_name]

            # Apply Chebyshev filter to predictions
            Z_base_filtered = chebyshev_recurrence(L_base_scaled, Z_base, coeffs)
            Z_cond_filtered = chebyshev_recurrence(L_cond_scaled, Z_control, coeffs)

            # Compute energy (dimension-normalized by BOTH N and d for scale-invariance)
            # E = ||Z_filtered||_F^2 / (N * d)
            # This ensures energy is O(1) regardless of graph size
            e_base = (torch.norm(Z_base_filtered, p='fro') ** 2) / (N * d)
            e_cond = (torch.norm(Z_cond_filtered, p='fro') ** 2) / (N * d)

            E_base_list.append(e_base)
            E_cond_list.append(e_cond)

        if len(E_base_list) == 0:
            # No valid bands, return zero loss
            return torch.tensor(0.0, device=device), {}

        E_base = torch.stack(E_base_list)  # [num_bands]
        E_cond = torch.stack(E_cond_list)  # [num_bands]

        # EMA smoothing
        if self.E_ema_base is None:
            # Initialize EMA
            self.E_ema_base = E_base.detach()
            self.E_ema_cond = E_cond.detach()
        else:
            # Update EMA
            self.E_ema_base = self.ema_tau * self.E_ema_base + (1 - self.ema_tau) * E_base.detach()
            self.E_ema_cond = self.ema_tau * self.E_ema_cond + (1 - self.ema_tau) * E_cond.detach()

        # Compute loss using EMA values
        loss = torch.sum((self.E_ema_base - self.E_ema_cond) ** 2)

        # Prepare logging dict
        E_dict = {
            'E_low_base': E_base[0].item() if len(E_base) > 0 else 0.0,
            'E_mid_base': E_base[1].item() if len(E_base) > 1 else 0.0,
            'E_high_base': E_base[2].item() if len(E_base) > 2 else 0.0,
            'E_low_cond': E_cond[0].item() if len(E_cond) > 0 else 0.0,
            'E_mid_cond': E_cond[1].item() if len(E_cond) > 1 else 0.0,
            'E_high_cond': E_cond[2].item() if len(E_cond) > 2 else 0.0,
        }

        return loss, E_dict

    def forward(self, cls_loss, Z_base, Z_control, L_base=None, L_cond=None, band_filters=None, lambda_max=None, model=None):
        """
        Compute composite loss.

        Args:
            cls_loss: Classification loss (scalar)
            Z_base: Base predictions [batch_size, num_classes]
            Z_control: Control predictions [batch_size, num_classes]
            L_base: Base Laplacian [N, N] (optional, for spectral loss)
            L_cond: Condition Laplacian [N, N] (optional, for spectral loss)
            band_filters: Dict with band coefficients (optional, for spectral loss)
            lambda_max: Max eigenvalue (optional, for spectral loss)
            model: Model instance (optional, for LoRA regularization)

        Returns:
            total_loss: Scalar tensor
            loss_dict: Dict with all loss components
        """
        device = Z_base.device
        loss_dict = {
            'cls': cls_loss.item() if isinstance(cls_loss, torch.Tensor) else cls_loss,
        }

        total_loss = cls_loss

        # Consistency loss
        if self.enable_cons and self.lambda_cons > 0:
            L_cons = self.consistency_loss(Z_base, Z_control)
            total_loss = total_loss + self.lambda_cons * L_cons
            loss_dict['cons'] = L_cons.item()
        else:
            loss_dict['cons'] = 0.0

        # Spectral alignment loss
        if self.enable_spec and self.lambda_spec > 0 and L_cond is not None and band_filters is not None:
            # Create identity Laplacian for base if not provided
            if L_base is None:
                N = Z_base.size(0)
                L_base = torch.eye(N, device=device)

            L_spec, E_dict = self.spectral_loss(Z_base, Z_control, L_base, L_cond, band_filters, lambda_max)
            total_loss = total_loss + self.lambda_spec * L_spec
            loss_dict['spec'] = L_spec.item()
            loss_dict.update(E_dict)

            # Compute spec/cls ratio for monitoring
            if cls_loss > 0:
                loss_dict['spec_cls_ratio'] = (L_spec / cls_loss).item()
        else:
            loss_dict['spec'] = 0.0

        # LoRA regularization (Issue 3: unified into composite loss)
        if self.enable_lora and self.lambda_lora > 0 and model is not None:
            from models.lora_utils import collect_lora_regularization
            L_lora = collect_lora_regularization(model)
            total_loss = total_loss + self.lambda_lora * L_lora
            loss_dict['lora'] = L_lora.item()
        else:
            loss_dict['lora'] = 0.0

        # Total loss
        loss_dict['total'] = total_loss.item()

        return total_loss, loss_dict

    def reset_ema(self):
        """Reset EMA buffers (e.g., for new seed)"""
        self.E_ema_base = None
        self.E_ema_cond = None
