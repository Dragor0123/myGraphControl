"""
Chebyshev Spectral Filters for Band-Gating

Implements:
- Scaled Laplacian for Chebyshev polynomials
- Chebyshev filter recurrence
- Band-pass filter coefficients (low/mid/high)
"""

import torch
import torch.nn as nn


def scale_laplacian(L, lambda_max=None):
    """
    Scale Laplacian to [-1, 1] for Chebyshev polynomials

    L_scaled = 2/λ_max * L - I

    Args:
        L: Laplacian matrix [N, N] (dense or sparse)
        lambda_max: Maximum eigenvalue (if None, assume 2.0 for normalized Laplacian)

    Returns:
        L_scaled: Scaled Laplacian in [-1, 1]
    """
    if lambda_max is None:
        # Fallback: normalized Laplacian has λ_max ≈ 2.0
        lambda_max = 2.0

    N = L.size(0)
    device = L.device

    # L_scaled = (2/λ_max) * L - I
    if L.is_sparse:
        # Sparse path: 바로 sparse identity matrix 생성 (dense I 생성 X)
        idx = torch.arange(N, device=device)
        I_sparse = torch.sparse_coo_tensor(
            torch.vstack([idx, idx]),
            torch.ones(N, device=device),
            (N, N)
        ).coalesce()
        L_scaled = (2.0 / lambda_max) * L - I_sparse
    else:
        # Dense path
        I = torch.eye(N, device=device)
        L_scaled = (2.0 / lambda_max) * L - I

    return L_scaled


def chebyshev_recurrence(L_scaled, H, coeffs, K=None):
    """
    Apply Chebyshev filter to features using recurrence relation

    T_0(L)H = H
    T_1(L)H = L*H
    T_k(L)H = 2*L*T_{k-1}(L)H - T_{k-2}(L)H

    Output: Σ_k c_k * T_k(L)H

    Args:
        L_scaled: Scaled Laplacian in [-1, 1] [N, N]
        H: Input features [N, d]
        coeffs: Chebyshev coefficients [K+1] tensor
        K: Polynomial order (inferred from len(coeffs)-1 if None)

    Returns:
        Filtered features [N, d]
    """
    device = H.device
    N, d = H.shape

    if K is None:
        K = len(coeffs) - 1

    # Initialize Chebyshev polynomials
    T = []
    T.append(H)  # T_0 = H

    if K >= 1:
        if L_scaled.is_sparse:
            T.append(torch.sparse.mm(L_scaled, H))  # T_1 = L*H
        else:
            T.append(torch.mm(L_scaled, H))

    # Recurrence: T_k = 2*L*T_{k-1} - T_{k-2}
    for k in range(2, K + 1):
        if L_scaled.is_sparse:
            T_k = 2.0 * torch.sparse.mm(L_scaled, T[-1]) - T[-2]
        else:
            T_k = 2.0 * torch.mm(L_scaled, T[-1]) - T[-2]
        T.append(T_k)

    # Weighted sum: Σ c_k * T_k
    out = torch.zeros_like(H)
    for k in range(min(K + 1, len(coeffs))):
        out += coeffs[k] * T[k]

    return out


def get_cheb_coeffs(band='low', K=3):
    """
    Get Jackson-Chebyshev coefficients for band-pass filters

    Band definitions (for λ ∈ [0, 2] → scaled λ ∈ [-1, 1]):
    - Low:  λ ∈ [0, 0.5]   → scaled ≈ [-1, -0.5]
    - Mid:  λ ∈ [0.5, 1.5] → scaled ≈ [-0.5, 0.5]
    - High: λ ∈ [1.5, 2.0] → scaled ≈ [0.5, 1.0]

    Args:
        band: 'low', 'mid', or 'high'
        K: Polynomial order (default 3)

    Returns:
        coeffs: [K+1] tensor
    """
    # Empirical Jackson-Chebyshev coefficients for K=3
    coeffs_dict = {
        'low': torch.tensor([0.5, 0.3, 0.1, 0.1]),
        'mid': torch.tensor([0.0, 0.5, 0.3, 0.2]),
        'high': torch.tensor([-0.5, 0.2, 0.5, 0.8]),
    }

    if band not in coeffs_dict:
        raise ValueError(f"Unknown band: {band}. Choose from 'low', 'mid', 'high'")

    coeffs = coeffs_dict[band]

    # Trim or pad to match K
    if K + 1 < len(coeffs):
        coeffs = coeffs[:K+1]
    elif K + 1 > len(coeffs):
        # Pad with zeros
        coeffs = torch.cat([coeffs, torch.zeros(K + 1 - len(coeffs))])

    return coeffs


class BandGatingFilter(nn.Module):
    """
    Band-gating with learnable gates for low/mid/high frequency bands

    Usage:
        filter = BandGatingFilter(hidden_dim=128, cheb_k=3, norm_per_band=False)
        U_gated, alphas, band_stats = filter(L_cond, H, lambda_max=2.0)
    """

    def __init__(self, hidden_dim, cheb_k=3, init_logit=-2.0, norm_per_band=False):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.cheb_k = cheb_k
        self.norm_per_band = norm_per_band

        # Learnable band gates (init to sigmoid(-2) ≈ 0.12)
        self.band_logits = nn.Parameter(torch.tensor([init_logit, init_logit, init_logit]))

        # Layer normalization
        if norm_per_band:
            # Per-band normalization: U = Σ α_b LN(U_b)
            self.layer_norm_low = nn.LayerNorm(hidden_dim)
            self.layer_norm_mid = nn.LayerNorm(hidden_dim)
            self.layer_norm_high = nn.LayerNorm(hidden_dim)
            self.layer_norm = None  # Not used in per-band mode
        else:
            # Post-aggregation normalization (default): U = LN(Σ α_b U_b)
            self.layer_norm = nn.LayerNorm(hidden_dim)

        # Register Chebyshev coefficients as buffers (not trainable)
        self.register_buffer('cheb_low', get_cheb_coeffs('low', K=cheb_k))
        self.register_buffer('cheb_mid', get_cheb_coeffs('mid', K=cheb_k))
        self.register_buffer('cheb_high', get_cheb_coeffs('high', K=cheb_k))

    def forward(self, L_cond, H, lambda_max=None, alpha_high_max=None):
        """
        Apply band-gating to features

        Args:
            L_cond: Condition Laplacian [N, N]
            H: Input features [N, d]
            lambda_max: Max eigenvalue of L_cond (for scaling)
            alpha_high_max: Optional cap on high-band gate (e.g., 0.5 for heterophily)

        Returns:
            U_gated: Band-gated features [N, d]
            alphas: Band gate values [3] (for logging)
            band_stats: Dict with RMS and variance per band (for monitoring)
        """
        # Scale Laplacian
        L_scaled = scale_laplacian(L_cond, lambda_max)

        # Apply 3 band filters
        U_low = chebyshev_recurrence(L_scaled, H, self.cheb_low, K=self.cheb_k)
        U_mid = chebyshev_recurrence(L_scaled, H, self.cheb_mid, K=self.cheb_k)
        U_high = chebyshev_recurrence(L_scaled, H, self.cheb_high, K=self.cheb_k)

        # Compute band statistics (for monitoring high-freq explosion)
        with torch.no_grad():
            rms_low = torch.sqrt(torch.mean(U_low ** 2)).item()
            rms_mid = torch.sqrt(torch.mean(U_mid ** 2)).item()
            rms_high = torch.sqrt(torch.mean(U_high ** 2)).item()

            var_low = torch.var(U_low).item()
            var_mid = torch.var(U_mid).item()
            var_high = torch.var(U_high).item()

        band_stats = {
            'rms_low': rms_low,
            'rms_mid': rms_mid,
            'rms_high': rms_high,
            'var_low': var_low,
            'var_mid': var_mid,
            'var_high': var_high,
            'rms_ratio_high_low': rms_high / (rms_low + 1e-8),  # High/Low ratio for explosion detection
        }

        # Learnable gates (sigmoid for [0, 1])
        alphas = torch.sigmoid(self.band_logits)

        # Optional: cap high-band for heterophily
        if alpha_high_max is not None:
            alphas = alphas.clone()  # avoid in-place op
            alphas[2] = torch.clamp(alphas[2], max=alpha_high_max)

        # Weighted sum with optional per-band normalization
        if self.norm_per_band:
            # Per-band normalization: U = Σ α_b LN(U_b)
            # This mitigates inter-band scale bias
            U_low_norm = self.layer_norm_low(U_low)
            U_mid_norm = self.layer_norm_mid(U_mid)
            U_high_norm = self.layer_norm_high(U_high)
            U_norm = alphas[0] * U_low_norm + alphas[1] * U_mid_norm + alphas[2] * U_high_norm
        else:
            # Post-aggregation normalization (default): U = LN(Σ α_b U_b)
            U_gated = alphas[0] * U_low + alphas[1] * U_mid + alphas[2] * U_high
            U_norm = self.layer_norm(U_gated)

        return U_norm, alphas, band_stats


# Sanity check
if __name__ == '__main__':
    print("Testing filters.py...")

    # Test scale_laplacian
    N = 10
    L = torch.eye(N) * 2.0 - torch.rand(N, N) * 0.1
    L = (L + L.t()) / 2  # symmetrize
    L_scaled = scale_laplacian(L, lambda_max=2.0)
    print(f"✓ scale_laplacian: L_scaled range [{L_scaled.min():.3f}, {L_scaled.max():.3f}]")

    # Test chebyshev_recurrence
    H = torch.randn(N, 16)
    coeffs = torch.tensor([0.5, 0.3, 0.1, 0.1])
    H_filtered = chebyshev_recurrence(L_scaled, H, coeffs, K=3)
    print(f"✓ chebyshev_recurrence: H {H.shape} → H_filtered {H_filtered.shape}")

    # Test BandGatingFilter
    filter_module = BandGatingFilter(hidden_dim=16, cheb_k=3)
    U_gated, alphas = filter_module(L, H, lambda_max=2.0)
    print(f"✓ BandGatingFilter: alphas = {alphas.detach().numpy()}")
    print(f"  U_gated shape: {U_gated.shape}")

    print("\nAll tests passed!")
