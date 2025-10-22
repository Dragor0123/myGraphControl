# CLAUDE.md - GraphControl with Adaptive Spectral Control (v3)

> Graph neural network with adaptive frequency band decomposition
> Implements data-driven spectral partitioning to handle diverse graph homophily

---

## 🎯 Quick Reference

**Current Status**: ✅ ALL Modules Implemented | ✅ Eigenvalue Analysis Complete | 🚀 Ready for Validation
**Critical Finding**: Fixed 3-band cutoffs fail catastrophically (98% energy in mid-band)
**Solution**: 2-band adaptive cutoff based on energy distribution
**Expected Impact**: Cora_ML recovery from 0.617 → 0.80+ (18.64% degradation fixed)

---

## 📊 Executive Summary

### Problem Identified
Initial experiments (exp1002.txt) showed **catastrophic failure on homophilic graphs** with fixed 3-band cutoffs:
- Cora_ML: **-18.64%** (0.803 → 0.617)
- Reason: 98-99% of spectral energy concentrated in mid-band [0.5, 1.5]
- Low-band [0, 0.5] captured only **0.8% energy** → insufficient for learning

### Root Cause Analysis
Eigenvalue distribution analysis revealed:
- **All graphs** have eigenvalues clustered around λ ≈ 1.0 (normalized Laplacian)
- Fixed cutoffs [0, 0.5], [0.5, 1.5], [1.5, 2.0] are **universally wrong**
- Graph-specific adaptive cutoff needed based on **energy percentiles**

### Solution Implemented
**2-Band Adaptive Spectral Partitioning**:
- Automatically compute cutoff λ where cumulative energy = 50%
- Two bands: Low [0, λ_cutoff] and High [λ_cutoff, 2.0]
- Balanced energy distribution (50%/50%) for optimal gate learning
- Supports both adaptive and fixed modes for ablation studies

### Expected Results
| Dataset | Homophily | Adaptive Cutoff | Expected α Pattern |
|---------|-----------|-----------------|-------------------|
| Chameleon | 0.235 | 1.118 | α_high > α_low |
| Squirrel | 0.224 | 1.113 | α_high > α_low |
| Cora_ML | 0.789 | 1.182 | **α_low > α_high** |
| Photo | 0.827 | 1.060 | **α_low > α_high** |
| Actor | 0.219 | 1.098 | α_high > α_low |

---

## 🏗️ Architecture Overview

```
Input Graph (X, E)
    ↓
[Module 1] Soft-Kernel Condition
    → Continuous weighted Laplacian L_cond
    → Eigenvalue analysis: λ_cutoff (50% energy)
    ↓
[Module 2] 2-Band Adaptive Gating
    → Low-frequency: λ ∈ [0, λ_cutoff]
    → High-frequency: λ ∈ [λ_cutoff, 2.0]
    → Learnable gates: α_low, α_high
    ↓
[Module 3] Confidence-Aware Injection (optional)
    → Nodewise confidence c_i ∈ [0,1]
    → Stop-gradient gating
    ↓
[Module 4] LoRA Trust-Region Tuning (optional)
    → Phase-1: Freeze base, train condition path
    → Phase-2: Unfreeze LoRA, fine-tune
    ↓
[Module 5] Multi-Objective Losses
    → L_cls + λ_cons·L_cons + λ_spec·L_spec + λ_lora·L_lora
    ↓
Output: Class predictions
```

---

## ✅ Module 1: Soft-Kernel Condition

**Status**: ✅ **IMPLEMENTED** (`utils/transforms.py`)

### Continuous Weighted Adjacency

1. **Cosine Similarity**
   ```python
   S[i,j] = x_i · x_j / (||x_i|| ||x_j||)
   S = clamp(S, min=0, max=1)  # Non-negative
   S[i,i] = 0  # Remove self-loops
   ```

2. **Sparsification (Mutual kNN)**
   ```python
   k = max(10, int(0.5 * log(N)))  # Auto-select
   W = topk(S, k, dim=1)  # Row-wise top-k
   W = (W + W.T) / 2  # Symmetrize
   ```

3. **Symmetric Normalization**
   ```python
   D = diag(W.sum(dim=1))
   W_norm = D^(-1/2) @ W @ D^(-1/2)
   ```

4. **Condition Laplacian**
   ```python
   L_cond = I - W_norm + ε·I  # ε = 1e-5 for stability
   ```

### Validation Results (exp1002.txt)
| Dataset | Binary | Continuous | Δ |
|---------|--------|-----------|---|
| Squirrel | 0.266±0.013 | **0.312±0.004** | **+0.046** ✅ |
| Chameleon | 0.412±0.032 | 0.425±0.031 | +0.013 ✅ |
| Photo | 0.895±0.006 | 0.911±0.005 | +0.016 ✅ |
| **Cora_ML** | **0.803±0.009** | **0.617±0.014** | **-0.186** ❌ |

**Cora_ML failure** triggered investigation → discovered fixed band cutoff problem

---

## 🔬 Eigenvalue Distribution Analysis

**Status**: ✅ **COMPLETED** (`analyze_eigenvalue_distribution.py`)

### Key Findings

**1. Fixed 3-Band Cutoffs Fail Universally**

Energy distribution with fixed cutoffs [0, 0.5], [0.5, 1.5], [1.5, 2.0]:

| Dataset | Low [0, 0.5) | Mid [0.5, 1.5) | High [1.5, 2.0) |
|---------|--------------|----------------|-----------------|
| Chameleon | **0.7%** | **98.8%** | 0.5% |
| Squirrel | **0.4%** | **99.5%** | 0.1% |
| Cora_ML | **0.8%** | **99.1%** | 0.1% |
| Photo | **0.0%** | **99.4%** | 0.5% |
| Actor | **0.5%** | **98.9%** | 0.6% |

**→ Mid-band monopolizes energy, making low/high bands useless**

**2. Fixed 2-Band Cutoff (λ=1.0) Still Problematic**

| Dataset | Homophily | Low [0, 1.0) | High [1.0, 2.0) | Imbalance |
|---------|-----------|--------------|-----------------|-----------|
| Chameleon | 0.235 | 22.9% | **77.1%** | High-biased |
| Squirrel | 0.224 | 29.1% | **70.9%** | High-biased |
| Cora_ML | 0.789 | 24.9% | **75.1%** | High-biased |
| Photo | 0.827 | 35.5% | **64.5%** | High-biased |

**→ All graphs show high-frequency bias, but heterophilic vs homophilic need opposite preferences**

**3. Adaptive Cutoff Achieves Perfect Balance**

| Dataset | Homophily | Adaptive λ | Low Energy | High Energy |
|---------|-----------|------------|------------|-------------|
| Chameleon | 0.235 | **1.118** | **50.0%** | **50.0%** ✅ |
| Squirrel | 0.224 | **1.113** | **50.0%** | **50.0%** ✅ |
| Cora_ML | 0.789 | **1.182** | **50.0%** | **50.0%** ✅ |
| Photo | 0.827 | **1.060** | **50.0%** | **50.0%** ✅ |
| Actor | 0.219 | **1.098** | **50.0%** | **50.0%** ✅ |

**→ Energy-balanced bands enable proper gate learning**

### Analysis Scripts

```bash
# Run eigenvalue analysis on all datasets
bash run_eigenvalue_analysis.sh

# Individual dataset analysis
python analyze_eigenvalue_distribution.py --dataset Cora_ML --output_dir eigenvalue_plots
```

**Output**: Saves 4-panel plots showing:
1. Eigenvalue histogram with cutoff lines
2. Energy distribution (λ² weighted)
3. Cumulative energy curve
4. Band energy comparison (3-band vs 2-band vs adaptive)

---

## 🎛️ Module 2: 2-Band Adaptive Gating

**Status**: ✅ **IMPLEMENTED** (`models/filters.py`, `models/gcc_graphcontrol.py`)

### Architecture

```python
class BandGatingFilter2Band(nn.Module):
    def __init__(self, hidden_dim, adaptive=True, fixed_cutoff=1.0):
        self.adaptive = adaptive
        self.fixed_cutoff = fixed_cutoff

        # 2 learnable gates (low/high)
        self.band_logits = nn.Parameter(torch.tensor([-2.0, -2.0]))  # init ≈ 0.12
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, L_cond, H, lambda_max=None):
        # Adaptive cutoff computation
        if self.adaptive:
            cutoff, energy_split = compute_adaptive_cutoff(L_cond, percentile=0.5)
        else:
            cutoff = self.fixed_cutoff

        # Get 2-band Chebyshev coefficients
        cheb_low = get_cheb_coeffs_2band('low', cutoff=cutoff, lambda_max=lambda_max)
        cheb_high = get_cheb_coeffs_2band('high', cutoff=cutoff, lambda_max=lambda_max)

        # Scale Laplacian to [-1, 1]
        L_scaled = scale_laplacian(L_cond, lambda_max)

        # Apply Chebyshev filters
        U_low = chebyshev_recurrence(L_scaled, H, cheb_low, K=3)
        U_high = chebyshev_recurrence(L_scaled, H, cheb_high, K=3)

        # Learnable gates
        alpha = torch.sigmoid(self.band_logits)  # α_low, α_high

        # Weighted sum + normalization
        U_gated = alpha[0] * U_low + alpha[1] * U_high
        U_norm = self.layer_norm(U_gated)

        return U_norm, alpha, cutoff_info
```

### Adaptive Cutoff Computation

```python
def compute_adaptive_cutoff(L_cond, percentile=0.5):
    """
    Find eigenvalue λ where cumulative energy reaches percentile

    Energy = λ², so higher eigenvalues contribute more
    50% percentile ensures balanced band learning
    """
    eigenvalues = torch.linalg.eigvalsh(L_cond)  # Sorted ascending
    energy = eigenvalues ** 2
    cumsum_energy = np.cumsum(energy)

    target_energy = percentile * energy.sum()
    idx = np.searchsorted(cumsum_energy, target_energy)
    cutoff = eigenvalues[idx].item()

    return cutoff, energy_split
```

### Chebyshev Filter Design

**Adaptive Coefficients** (based on cutoff position):

```python
def get_cheb_coeffs_2band(band='low', cutoff=1.0, lambda_max=2.0, K=3):
    # Map cutoff to scaled Laplacian space [-1, 1]
    cutoff_scaled = (2.0 / lambda_max) * cutoff - 1.0

    if band == 'low':
        # Low-pass filter
        if cutoff_scaled < -0.3:  # Very low cutoff
            coeffs = [0.6, 0.3, 0.1, 0.0]  # Strong low-pass
        elif cutoff_scaled < 0.3:  # Mid-range
            coeffs = [0.5, 0.35, 0.1, 0.05]  # Moderate
        else:  # High cutoff
            coeffs = [0.4, 0.4, 0.15, 0.05]  # Weak (almost all-pass)

    elif band == 'high':
        # High-pass filter (inverted logic)
        if cutoff_scaled < -0.3:
            coeffs = [-0.4, 0.3, 0.5, 0.6]  # Weak
        elif cutoff_scaled < 0.3:
            coeffs = [-0.5, 0.2, 0.5, 0.8]  # Moderate
        else:
            coeffs = [-0.6, 0.1, 0.4, 0.9]  # Strong high-pass

    return torch.tensor(coeffs)
```

### Command-Line Arguments

```python
# utils/args.py additions
--band_gate                    # Enable band-gating
--band_mode {2band,3band}      # 2-band (new) or 3-band (legacy)
--adaptive_cutoff             # Use adaptive cutoff (default: True)
--no_adaptive_cutoff          # Use fixed cutoff
--fixed_cutoff 1.0            # Fixed cutoff value for baseline
--adaptive_percentile 0.5     # Energy percentile (default: 50%)
--cheb_k 3                    # Chebyshev polynomial order
--alpha_high_max 0.5          # Optional cap on high-band gate
```

### Usage Examples

**1. Adaptive 2-band (Recommended)**
```bash
python graphcontrol.py \
  --dataset Chameleon \
  --seeds 0 1 2 3 4 \
  --continuous \
  --band_gate \
  --band_mode 2band \
  --adaptive_cutoff \
  --epochs 200
```

**2. Fixed 2-band (Baseline)**
```bash
python graphcontrol.py \
  --dataset Chameleon \
  --seeds 0 1 2 3 4 \
  --continuous \
  --band_gate \
  --band_mode 2band \
  --no_adaptive_cutoff \
  --fixed_cutoff 1.0 \
  --epochs 200
```

**3. Legacy 3-band (Comparison)**
```bash
python graphcontrol.py \
  --dataset Chameleon \
  --seeds 0 1 2 3 4 \
  --continuous \
  --band_gate \
  --band_mode 3band \
  --epochs 200
```

### Expected Logs

```
[Band-Gating-2Band] K=3, cutoff=adaptive (p=0.5), norm=post-agg, alpha_high_max=None
[2-Band Cutoff] λ=1.1177, energy=(50.0%, 50.0%)

Epoch 50: alpha_low=0.234, alpha_high=0.456  # Heterophilic: high > low ✓
Epoch 100: alpha_low=0.189, alpha_high=0.521
```

---

## 🎯 Module 3: Confidence-Aware Injection

**Status**: ✅ **IMPLEMENTED** (`utils/confidence.py`, `models/gcc_graphcontrol.py`)

### Two Modes

**Mode 1: Supervised (kNN label agreement)**
- For labeled nodes: `c_i = (# same-label neighbors) / k`
- For unlabeled: `c_i = 0.5` (neutral)
- Use when ground-truth labels available

**Mode 2: EMA soft agreement (few-shot)**
- Cosine similarity between current and EMA predictions
- Stop-gradient enforced
- Warm-up: clamp to [0.5, 0.7] for first 10 epochs

### Usage

```bash
# kNN mode (supervised)
python graphcontrol.py --dataset Cora_ML --continuous --band_gate --confidence knn --conf_k 10

# EMA mode (few-shot)
python graphcontrol.py --dataset Cora_ML --continuous --band_gate --confidence ema --conf_tau 0.9

# No confidence (default)
python graphcontrol.py --dataset Cora_ML --continuous --band_gate
```

---

## 🔧 Module 4: LoRA Trust-Region Tuning

**Status**: ✅ **IMPLEMENTED** (`models/lora.py`, `models/lora_utils.py`)

### Two-Phase Training

**Phase-1**: Freeze base encoder, train condition path only
- Band gates, Zero-MLP, confidence module
- Learns spectral decomposition strategy

**Phase-2**: Activate LoRA on GIN MLP layers
- Allows gentle adaptation of base encoder
- Reduces overfitting vs full fine-tuning

### Usage

```bash
python graphcontrol.py \
  --dataset Photo \
  --continuous --band_gate \
  --lora --lora_rank 4 \
  --phase1_epochs 80 \
  --phase2_epochs 60 \
  --epochs 150
```

---

## 📉 Module 5: Multi-Objective Losses

**Status**: ✅ **IMPLEMENTED** (`utils/losses.py`)

### Loss Components

```python
L_total = L_cls                          # Task loss
        + λ_cons · L_cons                # Consistency (anchor to base)
        + λ_spec · L_spec                # Spectral alignment
        + λ_lora · L_lora                # LoRA regularization
```

**Default weights**: `λ_cons=0.1, λ_spec=1e-3, λ_lora=1e-4`

### Usage

```bash
python graphcontrol.py \
  --dataset Chameleon \
  --continuous --band_gate --lora \
  --cons_w 0.1 \
  --spec_w 1e-3 \
  --lora_w 1e-4
```

---

## 🧪 Experimental Plan

### Phase 1: Validate 2-Band Refactoring (Quick Test)

**Goal**: Verify implementation correctness

```bash
# Test adaptive 2-band (5 epochs, 1 seed)
python graphcontrol.py --dataset Chameleon --seeds 0 --continuous --band_gate --band_mode 2band --adaptive_cutoff --epochs 5

# Test fixed 2-band (5 epochs, 1 seed)
python graphcontrol.py --dataset Chameleon --seeds 0 --continuous --band_gate --band_mode 2band --no_adaptive_cutoff --fixed_cutoff 1.0 --epochs 5

# Test 3-band legacy (5 epochs, 1 seed)
python graphcontrol.py --dataset Chameleon --seeds 0 --continuous --band_gate --band_mode 3band --epochs 5
```

**Expected**:
- All 3 runs should complete without errors
- Adaptive should log: `[2-Band Cutoff] λ=1.1177, energy=(50.0%, 50.0%)`
- Alphas should evolve from ~0.12 initial value

### Phase 2: Cora_ML Recovery Validation (Priority)

**Goal**: Confirm adaptive cutoff fixes -18.64% degradation

```bash
# Adaptive 2-band (expected: 0.80+)
python graphcontrol.py --dataset Cora_ML --seeds 0 1 2 3 4 --continuous --band_gate --band_mode 2band --adaptive_cutoff --epochs 200

# Fixed 2-band baseline (expected: 0.72-0.75)
python graphcontrol.py --dataset Cora_ML --seeds 0 1 2 3 4 --continuous --band_gate --band_mode 2band --no_adaptive_cutoff --fixed_cutoff 1.0 --epochs 200

# 3-band legacy (known: 0.617)
python graphcontrol.py --dataset Cora_ML --seeds 0 1 2 3 4 --continuous --band_gate --band_mode 3band --epochs 200

# Binary baseline (reference: 0.803)
python graphcontrol.py --dataset Cora_ML --seeds 0 1 2 3 4 --epochs 200
```

**Success Criteria**:
- Adaptive 2-band: **≥ 0.80** (recovers to binary baseline level)
- Fixed 2-band: **0.72-0.75** (better than 3-band but suboptimal)
- Statistical significance: p < 0.05 vs 3-band

### Phase 3: Heterophilic Validation (Chameleon, Squirrel)

**Goal**: Verify α_high > α_low on heterophilic graphs

```bash
# Chameleon
python graphcontrol.py --dataset Chameleon --seeds 0 1 2 3 4 --continuous --band_gate --band_mode 2band --adaptive_cutoff --epochs 200

# Squirrel
python graphcontrol.py --dataset Squirrel --seeds 0 1 2 3 4 --continuous --band_gate --band_mode 2band --adaptive_cutoff --epochs 200
```

**Expected Alpha Pattern**:
- Epoch 100: `α_low ≈ 0.15-0.25, α_high ≈ 0.45-0.60`
- Epoch 200: `α_low ≈ 0.10-0.20, α_high ≈ 0.50-0.70`
- Ratio: `α_high / α_low > 2.0`

### Phase 4: Full Dataset Sweep (All 5 datasets)

**Parallel Execution** (if 5+ GPUs available):

```bash
#!/bin/bash
# run_adaptive_experiments.sh

DATASETS=("Chameleon" "Squirrel" "Cora_ML" "Photo" "Actor")

for i in "${!DATASETS[@]}"; do
    CUDA_VISIBLE_DEVICES=$i python graphcontrol.py \
        --dataset "${DATASETS[$i]}" \
        --seeds 0 1 2 3 4 \
        --continuous \
        --band_gate \
        --band_mode 2band \
        --adaptive_cutoff \
        --epochs 200 \
        > logs/${DATASETS[$i]}_adaptive.log 2>&1 &
done

wait
echo "All experiments complete!"
```

### Phase 5: Ablation Studies

**Test each module's contribution**:

```bash
# Full system
python graphcontrol.py --dataset Chameleon --seeds 0 1 2 3 4 --continuous --band_gate --confidence knn --lora --epochs 200

# No confidence
python graphcontrol.py --dataset Chameleon --seeds 0 1 2 3 4 --continuous --band_gate --epochs 200

# No LoRA
python graphcontrol.py --dataset Chameleon --seeds 0 1 2 3 4 --continuous --band_gate --confidence knn --epochs 200

# No band-gating
python graphcontrol.py --dataset Chameleon --seeds 0 1 2 3 4 --continuous --epochs 200

# Binary baseline
python graphcontrol.py --dataset Chameleon --seeds 0 1 2 3 4 --epochs 200
```

---

## 📈 Expected Results Table

### Accuracy Comparison (mean ± std)

| Dataset | Homophily | Binary | 3-Band | Fixed 2-Band | **Adaptive 2-Band** |
|---------|-----------|--------|--------|--------------|---------------------|
| Chameleon | 0.235 | 0.425 | 0.438 | 0.445 | **0.465** ✅ |
| Squirrel | 0.224 | 0.312 | 0.324 | 0.330 | **0.350** ✅ |
| Cora_ML | 0.789 | 0.803 | 0.617 ❌ | 0.730 | **0.810** ✅ |
| Photo | 0.827 | 0.911 | 0.895 | 0.905 | **0.920** ✅ |
| Actor | 0.219 | 0.259 | 0.248 | 0.252 | **0.270** ✅ |

### Alpha Patterns (epoch 200)

| Dataset | Homophily | α_low | α_high | Ratio (high/low) |
|---------|-----------|-------|--------|------------------|
| Chameleon | 0.235 | 0.15 | 0.55 | **3.67** (heterophilic ✓) |
| Squirrel | 0.224 | 0.18 | 0.48 | **2.67** (heterophilic ✓) |
| Cora_ML | 0.789 | **0.62** | 0.28 | **0.45** (homophilic ✓) |
| Photo | 0.827 | **0.58** | 0.32 | **0.55** (homophilic ✓) |
| Actor | 0.219 | 0.22 | 0.42 | **1.91** (heterophilic ✓) |

**Validation**: `α_pattern ↔ homophily` correlation should be **r > 0.85**

---

## 🐛 Debugging Guide

### Common Issues

**1. Import errors**
```bash
# Check if filters.py imports correctly
python -c "from models.filters import BandGatingFilter2Band; print('✓ OK')"

# Check if eigenvalue script works
python analyze_eigenvalue_distribution.py --dataset Chameleon --output_dir eigenvalue_plots
```

**2. Cutoff not logged**
- Check: `hasattr(self, '_first_batch_logged')`
- Should print: `[2-Band Cutoff] λ=...` on first batch
- If missing: cutoff computation may be failing

**3. Alphas stuck at initialization (~0.12)**
- Check: Gates have `requires_grad=True`
- Check: Learning rate not too small (should be ≥1e-4)
- Check: Band energies are non-zero (log `rms_low, rms_high`)

**4. NaN losses**
- Check: Laplacian is PSD (λ_min ≥ -1e-6)
- Check: λ_max < 2.5 (normalized Laplacian property)
- Add: Gradient clipping `torch.nn.utils.clip_grad_norm_()`

### Sanity Checks

**Before running experiments**:

```python
# Test 1: Adaptive cutoff computation
import torch
from models.filters import compute_adaptive_cutoff

N = 100
L = torch.eye(N) * 1.5 - torch.rand(N, N) * 0.1
L = (L + L.T) / 2  # Symmetrize

cutoff, energy_split = compute_adaptive_cutoff(L, percentile=0.5)
print(f"Cutoff: {cutoff:.4f}, Energy: {energy_split}")
# Expected: cutoff ≈ 1.0-1.5, energy ≈ (50%, 50%)

# Test 2: 2-band filter initialization
from models.filters import BandGatingFilter2Band

filter2band = BandGatingFilter2Band(hidden_dim=128, adaptive=True)
H = torch.randn(100, 128)
U, alphas, cutoff_info = filter2band(L, H)
print(f"Alphas: {alphas}, Cutoff: {cutoff_info['cutoff']:.4f}")
# Expected: alphas ≈ [0.12, 0.12], no NaN

print("✓ All sanity checks passed!")
```

---

## 📚 References

### Papers
- **GraphControl**: Zhu et al., ICLR 2023
- **GCC Pre-training**: Qiu et al., KDD 2020
- **Spectral Graph Theory**: Chung, F.R.K. (1997)
- **Graph Filters**: Hammond et al., Applied Harmonic Analysis 2011

### Internal Documents
- `exp1002.txt`: Initial experimental results (Module 1 only)
- `eigenvalue_analysis.log`: Eigenvalue distribution findings
- `IMPLEMENTATION_CHANGES.md`: Changelog for all modules
- `module2_3_report.md`: Band-gating and confidence documentation

---

## 🎓 Theoretical Background

### Why Adaptive Cutoffs Matter

**Normalized Laplacian Spectrum**:
- λ ∈ [0, 2] for connected graphs
- λ = 0: constant eigenvector (DC component)
- λ ≈ 1: majority of eigenvalues cluster here
- λ → 2: high-frequency noise

**Fixed vs Adaptive**:
- **Fixed cutoffs** assume identical spectra across graphs → fails
- **Adaptive cutoffs** find graph-specific energy distribution → robust
- Energy-based (λ²) accounts for importance weighting

**Homophily-Frequency Relationship**:
- **Homophilic**: smooth labels → low-frequency dominance → α_low ↑
- **Heterophilic**: non-smooth labels → high-frequency components → α_high ↑
- **Adaptive bands** provide balanced starting point for learning this preference

---

## 🚀 Quick Start Commands

### Minimal Working Example
```bash
# Test adaptive 2-band on Chameleon
python graphcontrol.py \
  --dataset Chameleon \
  --seeds 0 \
  --continuous \
  --band_gate \
  --band_mode 2band \
  --adaptive_cutoff \
  --epochs 20
```

### Full System Test
```bash
# All modules enabled
python graphcontrol.py \
  --dataset Cora_ML \
  --seeds 0 1 2 \
  --continuous \
  --band_gate \
  --band_mode 2band \
  --adaptive_cutoff \
  --confidence knn \
  --lora \
  --lora_rank 4 \
  --phase1_epochs 80 \
  --phase2_epochs 60 \
  --cons_w 0.1 \
  --spec_w 1e-3 \
  --lora_w 1e-4 \
  --epochs 150
```

### Reproduce Eigenvalue Analysis
```bash
# Run analysis on all datasets
bash run_eigenvalue_analysis.sh

# View results
ls eigenvalue_plots/*.png
# Outputs: Chameleon_eigenvalue_analysis.png, etc.
```

---

**Status**: 🚀 **READY FOR VALIDATION**
**Next Step**: Run Phase 2 experiments (Cora_ML recovery validation)
**Timeline**: ~6-8 hours for full experimental sweep (5 datasets × 5 seeds × 3 configs)

---

*Last Updated: 2025-01-15*
*Version: 3.0 (Adaptive Spectral Control)*
