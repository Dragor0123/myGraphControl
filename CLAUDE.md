# CLAUDE.md - Spec-Control Implementation Guide (v2)

> Stabilized & generalized control-tuning for graphs (compatible with GCC/GraphControl).
> Refines Soft-Kernel, Band-Gating, Confidence, LoRA, and Spectral losses with code-ready specs.

---

## Quick Reference

**Current Status**: ✅ Module 1 (Soft-Kernel) complete | ⏳ Modules 2-5 ready to implement
**Hardware**: 6× RTX 4090
**Timeline**: ≤16 hours to full validation
**Validation**: exp1002.txt shows 5/6 datasets improved (Squirrel +17.1%, Actor -3.1%)

---

## 0) High-Level Modules

1. **✅ Soft-Kernel Condition** (continuous weighted graph)
   Cosine/RBF similarity → row-wise top-k → mutual-kNN → symmetric normalization → $L_{\text{cond}}$ → optional eig/pos-emb.
   **Files**: `utils/transforms.py:89-189`

2. **⏳ Band-Gating** (Chebyshev filter bank)
   Chebyshev filter bank on **scaled** Laplacian $\tilde{L}$ with 3 bands (low/mid/high), learnable gates $\alpha_b \in (0,1)$.
   **Target**: `models/gcc_graphcontrol.py`, `models/filters.py` (NEW)

3. **⏳ Confidence-Aware Injection**
   Nodewise confidence $c_i$ (kNN label agreement or EMA-pseudo **soft** agreement), applied as $V' = (c \odot V)$ **with stop-grad**.
   **Target**: `utils/confidence.py` (NEW), `models/gcc_graphcontrol.py`

4. **⏳ Trust-Region Tuning** (LoRA/Adapter)
   LoRA on **GIN MLP Linear layers** only; Phase-1 freeze base, Phase-2 unfreeze LoRA.
   **Target**: `models/encoder.py`, `graphcontrol.py`

5. **⏳ Stabilization Losses**
   $\mathcal{L} = \mathcal{L}_{\text{cls}} + \lambda_{\text{cons}}\mathcal{L}_{\text{cons}} + \lambda_{\text{spec}}\mathcal{L}_{\text{spec}} + \lambda_{\text{lora}}\|\Delta W\|_F^2$ with proper normalization.
   **Target**: `utils/losses.py` (NEW)

---

## 1) Soft-Kernel Condition

### 1.1 Build Weighted Adjacency

**Current Implementation**: `utils/transforms.py:89-189` (`obtain_attributes_continuous`)

**Input:** node features $X \in \mathbb{R}^{N\times d}$

**Process:**

1. **Similarity $S$**
   - **Default (IMPLEMENTED)**: cosine $S_{ij}=\frac{x_i^\top x_j}{\|x_i\|\|x_j\|}$
   - **Make non-negative**: `S = torch.clamp(S, min=0.0, max=1.0)` (current impl) or $(S+1)/2$ (alternative)
   - **Actor-mode (TODO)**: **RBF (self-tuning)** $S_{ij} = \exp(-\|x_i-x_j\|^2/\sigma_i\sigma_j)$
     where $\sigma_i$ = median kNN distance of $x_i$
   - Set diagonal $S_{ii}=0$

2. **Sparsify & Symmetrize (IMPLEMENTED)**
   - Keep **row-wise top-k** (default $k=\max(10,\lfloor 0.5\log N\rfloor)$)
   - **Mutual kNN** symmetrization: $W = \tfrac{1}{2}[\mathrm{topk}(S) + \mathrm{topk}(S)^\top]$

3. **Symmetric normalization (IMPLEMENTED)**
   - $D=\mathrm{diag}(W\mathbf{1})$, $\hat{W} = D^{-1/2} W D^{-1/2}$
   - (Optional) weight clipping at $\tau$ to prevent hub overweighting (TODO: low priority)

4. **Condition Laplacian (IMPLEMENTED)**
   - $L_{\text{cond}} = I - \hat{W}$
   - Numerical safety: $L_{\text{cond}} \leftarrow L_{\text{cond}} + \epsilon I$ with $\epsilon=10^{-5}$

**Sanity Check (IMPLEMENTED)**: `utils/transforms.py:180-187`
- PSD: $\lambda_{\min}\ge -10^{-6}$ (float tolerance)
- Upper bound: $\lambda_{\max} \le 2.5$ (normalized Laplacian property)

**Output:** $L_{\text{cond}}$ (+ optional pos-emb from its smallest eigenvectors)

**Usage:**
```bash
python graphcontrol.py --dataset Squirrel --continuous --topk 42
```

**Validation (exp1002.txt):**
| Dataset | Binary | Continuous | Δ |
|---------|--------|-----------|---|
| Squirrel | 0.266±0.013 | **0.312±0.004** | **+0.046** |
| Chameleon | 0.412±0.032 | 0.425±0.031 | +0.013 |
| Photo | 0.895±0.006 | 0.911±0.005 | +0.016 |
| Actor | 0.267±0.007 | 0.259±0.008 | -0.008 ⚠️ |

---

## 2) Band-Gating with Chebyshev Filters

### 2.1 Scaled Laplacian (CRITICAL - TODO)

Chebyshev polynomials assume spectrum in $[-1,1]$. **Must scale:**

$$\tilde{L} = \tfrac{2}{\lambda_{\max}(L_{\text{cond}})} L_{\text{cond}} - I$$

where $\lambda_{\max}$ = logged value from Module 1 (or 2.0 as fallback).

**Implementation Location**: `models/filters.py` (NEW file)

```python
def scale_laplacian(L_cond, lambda_max=None):
    """
    Scale Laplacian to [-1, 1] for Chebyshev polynomials
    """
    if lambda_max is None:
        # Fallback: assume normalized Laplacian
        lambda_max = 2.0

    L_scaled = (2.0 / lambda_max) * L_cond - torch.eye(L_cond.size(0), device=L_cond.device)
    return L_scaled
```

### 2.2 Band Kernels and Chebyshev Approximation

**Goal**: Define 3 smooth band-pass kernels $g_b(\lambda)$ over $[-1,1]$: **low/mid/high**

**Method**: Jackson-Chebyshev approximation of order **K=3** (default) to get coefficients $\{c_{b,0},\dots,c_{b,K}\}$

**Recurrence for applying a filter to features $H$:**

```python
def chebyshev_recurrence(L_scaled, H, coeffs, K=3):
    """
    Apply Chebyshev filter to H using recurrence

    T_0(L)H = H
    T_1(L)H = L*H
    T_k(L)H = 2*L*T_{k-1} - T_{k-2}

    Output: Σ_k c_k * T_k(L)H
    """
    device = H.device
    N, d = H.shape

    T = [H]  # T_0
    T.append(torch.sparse.mm(L_scaled, H))  # T_1

    for k in range(2, K+1):
        T_k = 2 * torch.sparse.mm(L_scaled, T[-1]) - T[-2]
        T.append(T_k)

    # Weighted sum
    out = torch.zeros_like(H)
    for k in range(K+1):
        out += coeffs[k] * T[k]

    return out
```

**Band Definitions (Jackson-Chebyshev coefficients):**

```python
# Low-band: λ ∈ [0, 0.5] → scaled ≈ [-1, -0.5]
CHEB_COEFFS_LOW = torch.tensor([0.5, 0.3, 0.1, 0.1])  # K=3

# Mid-band: λ ∈ [0.5, 1.5] → scaled ≈ [-0.5, 0.5]
CHEB_COEFFS_MID = torch.tensor([0.0, 0.5, 0.3, 0.2])

# High-band: λ ∈ [1.5, 2.0] → scaled ≈ [0.5, 1.0]
CHEB_COEFFS_HIGH = torch.tensor([-0.5, 0.2, 0.5, 0.8])
```

**Integration in `models/gcc_graphcontrol.py`:**

```python
class GCC_GraphControl(nn.Module):
    def __init__(self, ...):
        super().__init__()
        # ... existing code

        # Band-gating components
        self.use_band_gate = config.band_gate
        if self.use_band_gate:
            # Learnable gates (init to sigmoid(-2) ≈ 0.12)
            self.band_logits = nn.Parameter(torch.tensor([-2.0, -2.0, -2.0]))
            self.layer_norm = nn.LayerNorm(hidden_dim)

            # Chebyshev coefficients (fixed)
            self.register_buffer('cheb_low', torch.tensor([0.5, 0.3, 0.1, 0.1]))
            self.register_buffer('cheb_mid', torch.tensor([0.0, 0.5, 0.3, 0.2]))
            self.register_buffer('cheb_high', torch.tensor([-0.5, 0.2, 0.5, 0.8]))

    def forward_subgraph(self, x, x_sim, edge_index, batch, root_n_id, frozen=True):
        # ... existing base encoder
        H = self.encoder(x, edge_index)

        if self.use_band_gate:
            # Get condition Laplacian (from x_sim positional encoding)
            # TODO: Need to pass L_cond explicitly or reconstruct
            L_cond = self.reconstruct_laplacian(x_sim)  # NEW method
            L_scaled = scale_laplacian(L_cond)

            # Apply 3 band filters
            U_low = chebyshev_recurrence(L_scaled, H, self.cheb_low, K=3)
            U_mid = chebyshev_recurrence(L_scaled, H, self.cheb_mid, K=3)
            U_high = chebyshev_recurrence(L_scaled, H, self.cheb_high, K=3)

            # Learnable gates
            alpha = torch.sigmoid(self.band_logits)
            U_gated = alpha[0]*U_low + alpha[1]*U_mid + alpha[2]*U_high

            # Normalize before Zero-MLP
            U_norm = self.layer_norm(U_gated)
            V = self.zero_mlp(U_norm)
        else:
            # Original path (no band-gating)
            V = self.zero_mlp(H)

        # ... rest of forward
```

**Sanity Check**:
- When all $\alpha_b=0$, output should match base model (no condition)
- Log $\alpha_b$ values during training (should evolve from 0.12)

**Test Command**:
```bash
python graphcontrol.py --dataset Chameleon --seeds 0 \
  --continuous --band_gate --cheb_k 3 --epochs 20
# Check logs for alpha_low, alpha_mid, alpha_high evolution
```

---

## 3) Confidence-Aware Injection

### 3.1 Confidence $c_i \in [0,1]$

**Implementation**: `utils/confidence.py` (NEW file)

**Two Modes:**

**Mode 1: Supervised (kNN label agreement)**
```python
def compute_confidence_knn(features, labels, labeled_mask, k=10):
    """
    For each labeled node:
    c_i = (# neighbors with same label) / k
    For unlabeled: c_i = 0.5 (neutral)

    Args:
        features: [N, d] node features
        labels: [N] labels (with unlabeled = -1)
        labeled_mask: [N] bool mask
        k: number of neighbors

    Returns:
        c: [N] confidence scores
    """
    from sklearn.neighbors import NearestNeighbors

    N = features.size(0)
    c = torch.ones(N) * 0.5  # neutral default

    # Find kNN in feature space
    nbrs = NearestNeighbors(n_neighbors=k+1).fit(features.cpu().numpy())
    distances, indices = nbrs.kneighbors(features.cpu().numpy())

    for i in range(N):
        if labeled_mask[i]:
            neighbors = indices[i, 1:]  # exclude self
            neighbor_labels = labels[neighbors]
            # Count same-label neighbors
            same_label = (neighbor_labels == labels[i]).sum().item()
            c[i] = same_label / k

    return c.to(features.device)
```

**Mode 2: Few-shot / unlabeled (EMA-pseudo soft agreement)**
```python
class ConfidenceEMA:
    def __init__(self, num_nodes, tau=0.9, temperature=1.0):
        self.tau = tau
        self.temperature = temperature
        self.pred_ema = None

    def update(self, current_logits, epoch):
        """
        Soft agreement: cosine similarity between current and EMA predictions

        c_i = cosine(softmax(logits_i / T), softmax(EMA(logits_i) / T))

        Warm-up: first few epochs clamp c to [0.5, 0.7]
        """
        current_probs = F.softmax(current_logits / self.temperature, dim=1)

        if self.pred_ema is None:
            # Initialize EMA
            self.pred_ema = current_probs.detach()
            c = torch.ones(current_probs.size(0)) * 0.5
        else:
            # Update EMA
            self.pred_ema = self.tau * self.pred_ema + (1 - self.tau) * current_probs.detach()

            # Compute cosine similarity
            ema_probs = F.softmax(self.pred_ema / self.temperature, dim=1)
            c = F.cosine_similarity(current_probs, ema_probs, dim=1)

            # Map [-1, 1] → [0, 1]
            c = (c + 1) / 2

            # Warm-up: clamp to [0.5, 0.7] for first 10 epochs
            if epoch < 10:
                c = torch.clamp(c, min=0.5, max=0.7)

        return c.detach()  # Always stop-grad!
```

### 3.2 Apply Confidence Gating

**In `models/gcc_graphcontrol.py`:**

```python
def forward_subgraph(self, x, x_sim, edge_index, batch, root_n_id, labels=None, epoch=0, frozen=True):
    # ... band-gating (from Section 2)
    V = ...  # band-gated output

    if self.use_confidence:
        # Compute confidence
        if self.confidence_mode == 'knn' and labels is not None:
            c = compute_confidence_knn(x, labels, labeled_mask, k=10)
        elif self.confidence_mode == 'ema':
            logits_base = self.encoder(x, edge_index)  # base prediction
            c = self.confidence_ema.update(logits_base, epoch)
        else:
            c = torch.ones(x.size(0), device=x.device)  # no confidence

        # Apply nodewise gating (stop-grad enforced in compute functions)
        V_weighted = c.unsqueeze(1) * V  # [N, 1] * [N, d]
    else:
        V_weighted = V

    # ... rest of forward
```

**Optional: High-band cap for heterophily**
```python
# In band-gating section:
alpha = torch.sigmoid(self.band_logits)
if self.alpha_high_max is not None:
    alpha[2] = torch.clamp(alpha[2], max=self.alpha_high_max)  # e.g., 0.5
```

**Test Command**:
```bash
python graphcontrol.py --dataset Chameleon --seeds 0 \
  --continuous --band_gate --confidence knn --epochs 40
# Check confidence histogram in logs
```

---

## 4) Trust-Region via LoRA

### 4.1 LoRA Targets: GIN MLP Linear Layers

**Background**: GIN layer structure (from `models/encoder.py`):
```
GINConv(
  (mlp): Sequential(
    (0): Linear(in, hidden)
    (1): ReLU
    (2): Linear(hidden, out)
  )
)
```

**Target**: Wrap `Linear` layers in top 1-2 GIN layers with LoRA

**Implementation**: Use HuggingFace PEFT library

```bash
# Add to requirements.txt
peft>=0.7.0
```

**In `models/encoder.py` or `graphcontrol.py`:**

```python
from peft import LoraConfig, get_peft_model, TaskType

def apply_lora_to_gin(model, lora_rank=4, target_layers=[3, 4]):
    """
    Apply LoRA to GIN encoder's MLP Linear layers

    Args:
        model: GCC_GraphControl model
        lora_rank: LoRA rank (default 4)
        target_layers: GIN layer indices to target (default: top 2)
    """
    # Define target modules (adapt to actual structure)
    target_modules = []
    for layer_idx in target_layers:
        target_modules.append(f'encoder.gin_layers.{layer_idx}.mlp.0')  # first Linear
        target_modules.append(f'encoder.gin_layers.{layer_idx}.mlp.2')  # second Linear

    lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=1.0,
        target_modules=target_modules,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.FEATURE_EXTRACTION
    )

    model = get_peft_model(model, lora_config)
    return model
```

### 4.2 Training Schedule

**Phase-1: Freeze base, train condition path only**
```python
def freeze_base_enable_condition(model):
    """Phase-1: Freeze encoder, train gates/zero-mlp/confidence"""
    for name, param in model.named_parameters():
        if 'encoder' in name and 'lora' not in name:
            param.requires_grad = False
        else:
            param.requires_grad = True
```

**Phase-2: Activate LoRA**
```python
def enable_lora(model):
    """Phase-2: Unfreeze LoRA params, keep base frozen"""
    for name, param in model.named_parameters():
        if 'lora' in name:
            param.requires_grad = True
        elif 'encoder' in name:
            param.requires_grad = False  # keep base frozen
```

**In `graphcontrol.py` training loop:**
```python
# Before training
if config.lora:
    model = apply_lora_to_gin(model, lora_rank=config.lora_rank)

# Training loop
for epoch in range(config.epochs):
    # Phase transition
    if epoch == 0:
        freeze_base_enable_condition(model)
    elif epoch == config.phase1_epochs:
        enable_lora(model)
        print(f"[Phase-2] LoRA activated at epoch {epoch}")

    # ... normal training
```

**Test Command**:
```bash
python graphcontrol.py --dataset Photo --seeds 0 \
  --continuous --band_gate --confidence knn \
  --lora --lora_rank 4 --phase1 40 --phase2 40 --epochs 100
# Check param count: trainable/total
```

**Expected Logs**:
```
[Phase-1] Params: 125K trainable / 2.5M total (5.0%)
[Phase-2] Params: 145K trainable / 2.5M total (5.8%)  # LoRA adds ~20K
Train/Val gap: 0.05 (Phase-1) → 0.02 (Phase-2)  # reduced overfitting
```

---

## 5) Losses and Normalization

### 5.1 Composite Loss

$$
\mathcal{L} = \underbrace{\mathcal{L}_{\text{cls}}(Z,y)}_{\text{task}} + \lambda_{\text{cons}} \underbrace{\|\mathrm{stopgrad}(Z_{\text{base}})-Z\|_2^2}_{\mathcal{L}_{\text{cons}}} + \lambda_{\text{spec}} \underbrace{\sum_b (\widehat{E}_b - \widehat{E}_b^{\text{cond}})^2}_{\mathcal{L}_{\text{spec}}} + \lambda_{\text{lora}} \|\Delta W\|_F^2
$$

### 5.2 Implementation

**File**: `utils/losses.py` (NEW)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SpecControlLoss(nn.Module):
    def __init__(self, lambda_cons=0.1, lambda_spec=1e-3, lambda_lora=1e-4, ema_tau=0.9):
        super().__init__()
        self.lambda_cons = lambda_cons
        self.lambda_spec = lambda_spec
        self.lambda_lora = lambda_lora
        self.ema_tau = ema_tau

        # EMA for band energies
        self.E_ema_base = None
        self.E_ema_cond = None

    def consistency_loss(self, Z_base, Z_control):
        """
        Prevent controlled output from deviating too much from base
        L_cons = ||stopgrad(Z_base) - Z_control||^2 / N
        """
        Z_base_sg = Z_base.detach()
        return torch.mean((Z_base_sg - Z_control) ** 2)

    def spectral_loss(self, Z_base, Z_control, L_base, L_cond, band_filters):
        """
        Align band energies between base and condition graphs

        E_b = ||g_b(L) Z||_F^2 / dim(Z)  # dimension-normalized
        L_spec = Σ_b (E_b_base - E_b_cond)^2

        Args:
            Z_base, Z_control: [N, num_classes] logits
            L_base, L_cond: [N, N] Laplacian matrices
            band_filters: dict with keys 'low', 'mid', 'high'
                         values are Chebyshev coefficients
        """
        from models.filters import chebyshev_recurrence, scale_laplacian

        N, d = Z_base.shape
        num_bands = len(band_filters)

        # Scale Laplacians
        L_base_scaled = scale_laplacian(L_base)
        L_cond_scaled = scale_laplacian(L_cond)

        # Compute band energies
        E_base = []
        E_cond = []

        for band_name, coeffs in band_filters.items():
            # Apply Chebyshev filter
            Z_base_filtered = chebyshev_recurrence(L_base_scaled, Z_base, coeffs)
            Z_cond_filtered = chebyshev_recurrence(L_cond_scaled, Z_control, coeffs)

            # Energy (dimension-normalized)
            e_base = torch.norm(Z_base_filtered, p='fro') ** 2 / d
            e_cond = torch.norm(Z_cond_filtered, p='fro') ** 2 / d

            E_base.append(e_base)
            E_cond.append(e_cond)

        E_base = torch.stack(E_base)
        E_cond = torch.stack(E_cond)

        # EMA smoothing
        if self.E_ema_base is None:
            self.E_ema_base = E_base.detach()
            self.E_ema_cond = E_cond.detach()
        else:
            self.E_ema_base = self.ema_tau * self.E_ema_base + (1 - self.ema_tau) * E_base.detach()
            self.E_ema_cond = self.ema_tau * self.E_ema_cond + (1 - self.ema_tau) * E_cond.detach()

        # Use EMA for loss computation
        loss = torch.sum((self.E_ema_base - self.E_ema_cond) ** 2)

        return loss, {
            'E_low_base': E_base[0].item(),
            'E_mid_base': E_base[1].item(),
            'E_high_base': E_base[2].item(),
            'E_low_cond': E_cond[0].item(),
            'E_mid_cond': E_cond[1].item(),
            'E_high_cond': E_cond[2].item(),
        }

    def lora_regularization(self, model):
        """
        L_lora = ||ΔW||_F^2 for all LoRA parameters
        """
        lora_loss = 0.0
        for name, param in model.named_parameters():
            if 'lora' in name and param.requires_grad:
                lora_loss += torch.norm(param, p='fro') ** 2
        return lora_loss

    def forward(self, cls_loss, Z_base, Z_control, L_base, L_cond, band_filters, model):
        """
        Compute total loss

        Returns:
            total_loss: scalar
            loss_dict: dict with all components
        """
        # Consistency
        L_cons = self.consistency_loss(Z_base, Z_control)

        # Spectral alignment
        L_spec, E_dict = self.spectral_loss(Z_base, Z_control, L_base, L_cond, band_filters)

        # LoRA regularization
        L_lora = self.lora_regularization(model)

        # Total
        total = cls_loss + \
                self.lambda_cons * L_cons + \
                self.lambda_spec * L_spec + \
                self.lambda_lora * L_lora

        # Loss dictionary for logging
        loss_dict = {
            'total': total.item(),
            'cls': cls_loss.item(),
            'cons': L_cons.item(),
            'spec': L_spec.item(),
            'lora': L_lora.item(),
            'spec_cls_ratio': (L_spec / cls_loss).item(),  # target 0.1-0.3
        }
        loss_dict.update(E_dict)

        return total, loss_dict
```

### 5.3 Integration in `graphcontrol.py`

```python
from utils.losses import SpecControlLoss

# Initialize loss
criterion_cls = nn.CrossEntropyLoss()
criterion_spec = SpecControlLoss(
    lambda_cons=config.cons_w,
    lambda_spec=config.spec_w,
    lambda_lora=config.lora_w
)

# In training loop
for data in train_loader:
    # ... forward pass
    Z_base = model.forward_subgraph(x, x_sim, edge_index, batch, root_n_id, frozen=True, base_only=True)
    Z_control = model.forward_subgraph(x, x_sim, edge_index, batch, root_n_id, frozen=True, base_only=False)

    # Task loss
    cls_loss = criterion_cls(Z_control, labels)

    # Composite loss
    total_loss, loss_dict = criterion_spec(
        cls_loss, Z_base, Z_control,
        L_base, L_cond,
        band_filters={'low': model.cheb_low, 'mid': model.cheb_mid, 'high': model.cheb_high},
        model
    )

    total_loss.backward()
    optimizer.step()

    # Logging
    if step % 10 == 0:
        print(f"Step {step}: {loss_dict}")
        # Check spec/cls ratio (target 0.1-0.3)
        if loss_dict['spec_cls_ratio'] > 0.5:
            print(f"⚠️  Warning: Spectral loss too large, consider reducing lambda_spec")
```

**Default Hyperparameters** (from Section 7):
- $\lambda_{\text{cons}}=0.1$
- $\lambda_{\text{spec}}=1\times10^{-3}$
- $\lambda_{\text{lora}}=1\times10^{-4}$

**Test Command**:
```bash
python graphcontrol.py --dataset Chameleon --seeds 0 \
  --continuous --band_gate --confidence knn --lora \
  --cons_w 0.1 --spec_w 1e-3 --lora_w 1e-4 --epochs 50
# Monitor: spec_cls_ratio should be 0.1-0.3
```

---

## 6) Actor Edge Case Playbook

**Problem**: exp1002.txt shows Actor degraded -3.1% with vanilla continuous mode

**Order of Remedies** (apply step-by-step):

1. **Kernel switch**: cosine → **RBF (self-tuning σ)**
   ```python
   # In obtain_attributes_continuous:
   if kernel == 'rbf':
       # Compute pairwise distances
       dist = torch.cdist(X, X, p=2)  # [N, N]

       # Self-tuning σ_i = median kNN distance
       k_sigma = 10
       knn_dist, _ = torch.topk(dist, k_sigma + 1, largest=False, dim=1)
       sigma = knn_dist[:, -1]  # [N]

       # RBF kernel
       sigma_outer = sigma.unsqueeze(0) * sigma.unsqueeze(1)  # [N, N]
       S = torch.exp(-dist ** 2 / (2 * sigma_outer))
   ```

2. **Feature standardization**: z-score before similarity
   ```python
   # Before similarity computation
   X = (X - X.mean(dim=0)) / (X.std(dim=0) + 1e-8)
   ```

3. **k increase**: $k \leftarrow k + \delta$ (e.g., +10~20)
   ```bash
   --topk auto --topk_offset 20
   ```

4. **High-band cap**: $\alpha_{\text{high}}\le 0.5$
   ```python
   self.alpha_high_max = 0.5  # in model init
   alpha[2] = torch.clamp(alpha[2], max=self.alpha_high_max)
   ```

5. **Consistency ↑**: temporarily $\lambda_{\text{cons}} \leftarrow 0.2$
   ```bash
   --cons_w 0.2
   ```

**Monitor**: degree skew, $\lambda_{\max}(L_{\text{cond}})$, class-wise negative transfer (%)

**Actor Test Command**:
```bash
python graphcontrol.py --dataset Actor --seeds 0 1 2 3 4 \
  --continuous --kernel rbf --feature_norm zscore \
  --topk auto --topk_offset 20 \
  --band_gate --alpha_high_max 0.5 \
  --confidence ema --cons_w 0.2 \
  --lora --lora_rank 4 --phase1 80 --phase2 60
```

---

## 7) Experiments (≤16h, 6×4090)

### Datasets (7)
- **Homophilic**: Cora_ML (h=0.789), Photo (h=0.827), DBLP (h=0.828), Coauthor-Physics
- **Heterophilic**: Chameleon (h=0.235), Squirrel (h=0.224)
- **Problem case**: Actor (h=0.219) - needs Section 6 playbook
- **Optional**: USA-Airport (non-attributed)

### Default Hyperparameters

- **Soft-Kernel**: $k=\max(10,\lfloor 0.5\log N\rfloor)$, $\epsilon=10^{-5}$
- **Band-Gating**: Cheb-K=3, gates init $\theta_b=-2$ (sigmoid ≈ 0.12)
- **Confidence**: kNN k=10, EMA τ=0.9, warm-up 10 epochs
- **LoRA**: rank=4, α=1.0, dropout=0.05
- **Losses**: $\lambda_{\text{cons}}=0.1$, $\lambda_{\text{spec}}=1\times10^{-3}$, $\lambda_{\text{lora}}=1\times10^{-4}$
- **Training**: Phase-1 80 epochs, Phase-2 60 epochs, patience=50

### Full Spec-Control Command

```bash
python graphcontrol.py --dataset Chameleon --seeds 0 1 2 3 4 \
  --continuous --topk auto \
  --band_gate --cheb_k 3 \
  --confidence knn \
  --lora --lora_rank 4 --phase1 80 --phase2 60 \
  --cons_w 0.1 --spec_w 1e-3 --lora_w 1e-4 \
  --epochs 150 --patience 50
```

### Ablation Studies

Run these variants to validate each module:

1. **no_band**: Remove `--band_gate` (single gate)
2. **no_conf**: Remove `--confidence` (uniform weighting)
3. **no_lora**: Remove `--lora` (full fine-tuning)
4. **no_spec**: Set `--spec_w 0`
5. **binary**: Remove `--continuous` (baseline GraphControl)

### Timeline

**H0-H2**: Implement P1 (Band-Gating) + smoke test (Chameleon, Photo)
**H2-H5**: Implement P2 (Confidence) + 40-epoch runs (Chameleon, Squirrel, Photo, Actor)
**H5-H8**: Implement P3 (LoRA) + P4 (Losses) + short validation
**H8-H14**: Main experiments (6 GPUs parallel)
**H14-H16**: Analysis & reporting

### GPU Assignment (H8-H14)

```bash
# GPU 0: Chameleon (full Spec-Control)
CUDA_VISIBLE_DEVICES=0 python graphcontrol.py --dataset Chameleon --seeds 0 1 2 3 4 \
  --continuous --band_gate --confidence knn --lora \
  --cons_w 0.1 --spec_w 1e-3 --lora_w 1e-4 --phase1 80 --phase2 60 &

# GPU 1: Squirrel
CUDA_VISIBLE_DEVICES=1 python graphcontrol.py --dataset Squirrel ... &

# GPU 2: Photo
CUDA_VISIBLE_DEVICES=2 python graphcontrol.py --dataset Photo ... &

# GPU 3: DBLP
CUDA_VISIBLE_DEVICES=3 python graphcontrol.py --dataset DBLP ... &

# GPU 4: Cora_ML
CUDA_VISIBLE_DEVICES=4 python graphcontrol.py --dataset Cora_ML ... &

# GPU 5: Actor (kernel A/B test)
CUDA_VISIBLE_DEVICES=5 python graphcontrol.py --dataset Actor \
  --continuous --kernel cosine ... &
CUDA_VISIBLE_DEVICES=5 python graphcontrol.py --dataset Actor \
  --continuous --kernel rbf --feature_norm zscore --topk_offset 20 ... &

wait
```

---

## 8) Logging (Must-Have)

### Per-Epoch

- **Accuracy**: train/val/test
- **Loss components**: cls, cons, spec, lora, spec_cls_ratio
- **Band gates**: $\alpha_{\text{low}}, \alpha_{\text{mid}}, \alpha_{\text{high}}$
- **Mean confidence**: $\bar{c}$

### Per-Run

- **Spectrum**: $\lambda_{\min}, \lambda_{\max}$ of $L_{\text{cond}}$
- **Band energies**: $E_b$ (base vs cond) for each band
- **Parameter count**: base / trainable / total (%)

### Post-Run

- **5-seed statistics**: mean ± std accuracy
- **Negative transfer rate**: % nodes degraded vs base-only
- **Statistical tests**: paired t-test vs baselines (p<0.05)

**Logging Template**:
```python
log_dict = {
    'epoch': epoch,
    'train_acc': train_acc,
    'val_acc': val_acc,
    'loss_cls': loss_dict['cls'],
    'loss_cons': loss_dict['cons'],
    'loss_spec': loss_dict['spec'],
    'loss_lora': loss_dict['lora'],
    'spec_cls_ratio': loss_dict['spec_cls_ratio'],
    'alpha_low': alpha[0].item(),
    'alpha_mid': alpha[1].item(),
    'alpha_high': alpha[2].item(),
    'mean_confidence': c.mean().item(),
    'lambda_max': lambda_max,
}
wandb.log(log_dict)  # or tensorboard
```

---

## 9) Final Checklist (Pre-Merge)

- [ ] **Scaled Laplacian** for Chebyshev (use measured $\lambda_{\max}$ if available)
- [ ] **Cheb coefficients** for each band (Jackson-Chebyshev; order K=3)
- [ ] **Zero-MLP** with last-layer zero-init + LayerNorm
- [ ] **Confidence**: soft EMA agreement + warm-up + **stop-grad**
- [ ] **LoRA targets**: GIN MLP Linear only; Phase-1 freeze / Phase-2 enable
- [ ] **Spectral loss**: dimension-normalized, EMA-smoothed; log spec/cls ratio
- [ ] **Actor playbook**: RBF → z-score → k + δ → high-band cap → cons↑
- [ ] **Logging**: alphas, energies, lambdas, losses, negative-transfer %

---

## 10) File Structure

```
GraphControl/
├── models/
│   ├── gcc_graphcontrol.py          # MODIFY: Add band-gating, confidence, return Z_base/Z_control
│   ├── filters.py                    # NEW: Chebyshev filters (scale_laplacian, chebyshev_recurrence)
│   ├── encoder.py                    # MODIFY: LoRA wrapper support
│   └── mlp.py                        # Zero-MLP (check zero-init)
│
├── utils/
│   ├── transforms.py                 # ✅ DONE: obtain_attributes_continuous (Module 1)
│   ├── confidence.py                 # NEW: compute_confidence_knn, ConfidenceEMA
│   ├── losses.py                     # NEW: SpecControlLoss
│   └── args.py                       # MODIFY: Add all new flags
│
├── graphcontrol.py                   # MODIFY: Phase-1/2 schedule, composite loss, logging
│
└── diagnostics/                      # Optional: Add band energy analysis
```

---

## 11) Arguments to Add (`utils/args.py`)

```python
# Module 2: Band-Gating
self.parser.add_argument('--band_gate', action='store_true', help="use Chebyshev band-gating")
self.parser.add_argument('--cheb_k', type=int, default=3, help="Chebyshev polynomial order")
self.parser.add_argument('--alpha_high_max', type=float, default=None, help="cap high-band gate (e.g., 0.5 for heterophily)")

# Module 3: Confidence
self.parser.add_argument('--confidence', type=str, default='none', choices=['none', 'knn', 'ema'], help="confidence mode")
self.parser.add_argument('--conf_warmup', type=int, default=10, help="confidence warm-up epochs")

# Module 4: LoRA
self.parser.add_argument('--lora', action='store_true', help="use LoRA for trust-region tuning")
self.parser.add_argument('--lora_rank', type=int, default=4, help="LoRA rank")
self.parser.add_argument('--phase1', type=int, default=80, help="Phase-1 epochs (freeze base)")
self.parser.add_argument('--phase2', type=int, default=60, help="Phase-2 epochs (enable LoRA)")

# Module 5: Losses
self.parser.add_argument('--cons_w', type=float, default=0.1, help="consistency loss weight")
self.parser.add_argument('--spec_w', type=float, default=1e-3, help="spectral alignment loss weight")
self.parser.add_argument('--lora_w', type=float, default=1e-4, help="LoRA regularization weight")

# Actor mode
self.parser.add_argument('--kernel', type=str, default='cosine', choices=['cosine', 'rbf'], help="similarity kernel")
self.parser.add_argument('--feature_norm', type=str, default='none', choices=['none', 'zscore'], help="feature normalization")
self.parser.add_argument('--topk_offset', type=int, default=0, help="offset for top-k (Actor mode)")
```

---

## 12) Success Criteria

### Minimum Bar (Publishable)
- Spec-Control > Binary baseline on **6/7 datasets** (p<0.05)
- Heterophily gain > **+5%** on Chameleon/Squirrel
- Actor recovered to **≥ binary baseline** performance
- Ablations show each module contributes (win rate >60%)

### Stretch Goal
- Heterophily gain > **+10%**
- Few-shot setting (5-shot per class) shows LoRA benefit
- Negative transfer rate **< 5%** on all datasets

---

## 13) Deliverables (Post-16h)

### Tables

**Table 1**: Accuracy (mean ± std)
| Dataset | Binary Baseline | Spec-Control | Δ | p-value |
|---------|----------------|--------------|---|---------|
| ... | ... | ... | ... | ... |

**Table 2**: Ablation Win Rate
| Variant | vs Binary | vs No-Band | vs No-Conf | vs No-LoRA |
|---------|-----------|------------|------------|------------|
| Full | ? | ? | ? | ? |

**Table 3**: Negative Transfer Rate (%)
| Dataset | Binary | Spec-Control | Δ |
|---------|--------|--------------|---|
| ... | ... | ... | ... |

### Figures

- **Figure A**: Band Gate Evolution ($\alpha_b$ over epochs)
- **Figure B**: Band Energy Comparison ($E_b$ before/after)
- **Figure C**: Confidence Distribution (histogram per class)

### 3-Sentence Summary

1. Actor's kernel/hyperparameter sensitivity and recovery strategy
2. Band-gating effectiveness on heterophilic vs homophilic graphs
3. Statistical significance of full Spec-Control vs baselines

---

## Quick Debugging

**If training crashes**:
- [ ] Check Laplacian $\lambda_{max} < 2.5$ (logged by continuous mode)
- [ ] Verify band gates initialized to 0.12 (not random)
- [ ] Ensure LayerNorm added before Zero-MLP
- [ ] Check confidence $c_i$ is stop-grad (no backprop)

**If performance degrades**:
- [ ] Try $\lambda_{cons}$ ↑ to 0.2 (pull back to base)
- [ ] Clip high-band gate: $\alpha_{high} \le 0.5$
- [ ] Increase top-k sparsity: `--topk_offset 20`
- [ ] Switch kernel: cosine → RBF with self-tuning σ

**If band gates collapse to 0**:
- [ ] Initialize with sigmoid(logit=-2) ≈ 0.12 (not 0)
- [ ] Lower $\lambda_{spec}$ from 1e-3 to 1e-4
- [ ] Add entropy regularization: $-\sum \alpha_b \log \alpha_b$

**If Actor still fails**:
- [ ] Normalize features: z-score before similarity
- [ ] Increase $\lambda_{cons}$ to 0.3-0.5 (strong anchor)
- [ ] Reduce learning rate for condition path: 1e-4 vs 1e-3
- [ ] Try learnable temperature for RBF: $\sigma$ as parameter

---

## References

- **GraphControl**: Zhu et al., ICLR 2023
- **GCC Pre-training**: Qiu et al., KDD 2020
- **Spectral Graph Theory**: Chung, F.R.K. (1997)
- **Current results**: `exp1002.txt`, `implementation_summary.md`
- **Design doc**: `Spec-Control.md`

---

**Status**: Module 1 validated | Modules 2-5 specs ready
**Next**: Implement P1 (Band-Gating) → smoke test → P2-P4 → 16h validation
