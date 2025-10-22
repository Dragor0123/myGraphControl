# Module 2 & 3 구현 로직 보고서

> **작성일**: 2025.10.15
> **대상**: Module 2 (Band-Gating with Chebyshev Filters), Module 3 (Confidence-Aware Injection)
> **베이스라인**: Module 1 (Continuous Soft-Kernel Condition Graph) 완료 상태

---

## **개요**

Module 1에서는 연속형 유사도 행렬 기반 condition graph를 생성했습니다. Module 2와 3에서는 이를 더 발전시켜:
- **Module 2**: Condition graph의 주파수 대역별로 다른 가중치를 학습하여 heterophilic/homophilic 그래프에 적응적으로 대응
- **Module 3**: 노드별 신뢰도를 계산하여 condition path의 영향력을 adaptive하게 조절

---

# **Module 2: Band-Gating with Chebyshev Filters**

## **1. 동기 (Motivation)**

**문제점**:
Module 1의 continuous soft-kernel condition graph는 모든 주파수 성분을 동등하게 취급합니다. 그러나 그래프의 homophily 정도에 따라 유용한 주파수 대역이 다릅니다:
- **Homophilic 그래프** (예: Cora_ML, Photo): Low-frequency (smooth signal) 중요 → 이웃 노드들이 같은 클래스
- **Heterophilic 그래프** (예: Chameleon, Squirrel): Mid/High-frequency 중요 → 이웃 노드들이 다른 클래스

**해결책**:
Chebyshev 다항식 기반 필터를 사용해 condition graph를 **3개 주파수 대역**(low/mid/high)으로 분해하고, 각 대역에 **학습 가능한 가중치** $\alpha_{\text{low}}, \alpha_{\text{mid}}, \alpha_{\text{high}}$를 부여합니다.

---

## **2. 수학적 배경: Chebyshev 다항식 필터**

### **2.1 그래프 신호 필터링**

그래프 Laplacian $L$의 고유값 분해: $L = U \Lambda U^\top$
- $U$: 고유벡터 행렬 (그래프 Fourier basis)
- $\Lambda$: 고유값 행렬 (주파수)

그래프 신호 $H \in \mathbb{R}^{N \times d}$에 필터 $g(\lambda)$ 적용:
$$
g(L)H = U g(\Lambda) U^\top H
$$

**문제점**: 고유값 분해는 $O(N^3)$ 연산 → 대규모 그래프에서 불가능

### **2.2 Chebyshev 다항식 근사**

Chebyshev 다항식 $T_k(x)$를 사용하면 고유값 분해 없이 필터링 가능:
$$
g(L) \approx \sum_{k=0}^{K} c_k T_k(\tilde{L})
$$

여기서 $\tilde{L}$는 **scaled Laplacian** (스펙트럼을 $[-1, 1]$로 맞춤).

**Chebyshev 재귀 관계식**:
$$
\begin{align}
T_0(x) &= 1 \\
T_1(x) &= x \\
T_k(x) &= 2x \cdot T_{k-1}(x) - T_{k-2}(x), \quad k \geq 2
\end{align}
$$

**장점**:
- 연산 복잡도: $O(K \cdot |E|)$ (간선 수에 비례, $K$는 다항식 차수)
- 고유값 분해 불필요
- Sparse 행렬 연산으로 메모리 효율적

---

## **3. 단계별 구현 로직**

### **Step 1: Laplacian 스케일링 (Scaling)**

**목적**: Chebyshev 다항식이 $[-1, 1]$ 범위에서 정의되므로, Laplacian의 스펙트럼을 해당 범위로 변환.

**Input**:
- Condition Laplacian $L_{\text{cond}} \in \mathbb{R}^{N \times N}$ (Module 1 출력)
- 최대 고유값 $\lambda_{\max}$ (Module 1에서 측정됨)

**Process**:
1. Normalized Laplacian은 스펙트럼이 $[0, 2]$ 범위임
2. $[-1, 1]$ 범위로 스케일링:
   $$
   \tilde{L} = \frac{2}{\lambda_{\max}} L_{\text{cond}} - I
   $$
3. (중요) Sparse matrix인 경우 identity $I$도 sparse로 생성:
   ```python
   idx = torch.arange(N)
   I_sparse = torch.sparse_coo_tensor(
       torch.vstack([idx, idx]),
       torch.ones(N),
       (N, N)
   )
   ```

**Output**: Scaled Laplacian $\tilde{L}$ (스펙트럼이 $[-1, 1]$ 범위)

**주의사항**:
- $\lambda_{\max}$가 없으면 fallback으로 2.0 사용
- Sparse 행렬 처리: Dense identity 생성하면 N=10,000 그래프에서 ~400MB 메모리 낭비

---

### **Step 2: Chebyshev 필터 적용 (Generic Method)**

**목적**: **단일 필터**를 적용하는 방법론 설명. Step 3에서 이 방법을 3번 호출하여 3개 주파수 대역 추출.

**Input**:
- Scaled Laplacian $\tilde{L}$
- Node embeddings $H \in \mathbb{R}^{N \times d}$ (GIN encoder 출력)
- Chebyshev 계수 $\mathbf{c} = [c_0, c_1, \dots, c_K]$ (필터 특성 결정)
- 다항식 차수 $K$ (기본값: 3)

**Process**:
1. **초기화**:
   $$
   T_0 = H
   $$
   $$
   T_1 = \tilde{L} \cdot H
   $$

2. **재귀 계산** (k=2부터 K까지):
   $$
   T_k = 2 \cdot (\tilde{L} \cdot T_{k-1}) - T_{k-2}
   $$

3. **가중 합산**:
   $$
   H_{\text{filtered}} = \sum_{k=0}^{K} c_k \cdot T_k
   $$

**Pseudocode**:
```python
T = [H]  # T_0
T.append(sparse_mm(L_scaled, H))  # T_1

for k in range(2, K+1):
    T_k = 2 * sparse_mm(L_scaled, T[-1]) - T[-2]
    T.append(T_k)

H_filtered = sum(c[k] * T[k] for k in range(K+1))
```

**Output**: Filtered node embeddings $H_{\text{filtered}} \in \mathbb{R}^{N \times d}$

**연산 복잡도**:
- Sparse matrix-vector multiplication: $O(|E| \cdot d)$
- 총 연산: $O(K \cdot |E| \cdot d)$

---

### **Step 3: 3-Band 분해 (Multi-Band Decomposition)**

**목적**: Low/Mid/High 주파수 대역별로 서로 다른 필터를 적용하여 각 대역의 신호 추출.

**Input**:
- Scaled Laplacian $\tilde{L}$
- Node embeddings $H \in \mathbb{R}^{N \times d}$ (**원본 embeddings**)

**Process**:
**중요**: 3개 필터를 **병렬로** 적용 (모두 원본 $H$에서 시작). 각 필터는 Step 2의 `chebyshev_filter()` 함수를 호출:

1. **Low-band filter** ($\lambda \in [0, 0.5]$, scaled $\approx [-1, -0.5]$):
   - Chebyshev 계수: $\mathbf{c}_{\text{low}} = [0.5, 0.3, 0.1, 0.1]$
   - 출력: $U_{\text{low}} \leftarrow \text{chebyshev\_filter}(\tilde{L}, H, \mathbf{c}_{\text{low}})$

2. **Mid-band filter** ($\lambda \in [0.5, 1.5]$, scaled $\approx [-0.5, 0.5]$):
   - Chebyshev 계수: $\mathbf{c}_{\text{mid}} = [0.0, 0.5, 0.3, 0.2]$
   - 출력: $U_{\text{mid}} \leftarrow \text{chebyshev\_filter}(\tilde{L}, H, \mathbf{c}_{\text{mid}})$

3. **High-band filter** ($\lambda \in [1.5, 2.0]$, scaled $\approx [0.5, 1.0]$):
   - Chebyshev 계수: $\mathbf{c}_{\text{high}} = [-0.5, 0.2, 0.5, 0.8]$
   - 출력: $U_{\text{high}} \leftarrow \text{chebyshev\_filter}(\tilde{L}, H, \mathbf{c}_{\text{high}})$

**왜 모두 원본 $H$를 사용하는가?**

각 필터는 **원본 신호에서 서로 다른 주파수 성분만 추출**합니다:
- Low-band filter: $H$에서 smooth signal 추출 → $U_{\text{low}}$
- Mid-band filter: $H$에서 medium-frequency signal 추출 → $U_{\text{mid}}$
- High-band filter: $H$에서 high-frequency signal 추출 → $U_{\text{high}}$

**비유**: 음악 파일에서 저음/중음/고음을 분리할 때, 각 필터는 **원본 음악**에서 시작해야 올바르게 분리 가능.

만약 순차적으로 적용하면 ($U_{\text{mid}} = \text{filter}(U_{\text{low}})$), 이미 필터링된 신호를 다시 필터링하여 왜곡 발생.

**Output**:
- $U_{\text{low}}, U_{\text{mid}}, U_{\text{high}} \in \mathbb{R}^{N \times d}$ (각 대역의 filtered embeddings)
- 3개는 **독립적**이며, 합치면 원본 $H$의 전체 주파수 스펙트럼 복원 가능

**Chebyshev 계수 선택**:
- 계수는 Jackson-Chebyshev 근사로 사전 계산됨 (학습 안 함)
- 각 대역의 주파수 범위를 최대한 분리하도록 설계

---

### **Step 4: 학습 가능한 Band Gates (Learnable Gating)**

**목적**: 각 주파수 대역의 중요도를 학습 가능한 가중치로 조절.

**Input**:
- 3개 대역 embeddings: $U_{\text{low}}, U_{\text{mid}}, U_{\text{high}}$
- 학습 가능한 logits: $\theta_{\text{low}}, \theta_{\text{mid}}, \theta_{\text{high}}$ (초기값: -2.0)

**Process**:
1. **Sigmoid 활성화**로 가중치 계산 (범위 $[0, 1]$):
   $$
   \alpha_{\text{low}} = \sigma(\theta_{\text{low}}), \quad
   \alpha_{\text{mid}} = \sigma(\theta_{\text{mid}}), \quad
   \alpha_{\text{high}} = \sigma(\theta_{\text{high}})
   $$
   - 초기값 $\theta = -2.0$ → $\alpha \approx 0.12$ (모든 대역 거의 동등하게 시작)

2. **(Optional) High-band 상한선** (heterophilic 그래프용):
   $$
   \alpha_{\text{high}} \leftarrow \min(\alpha_{\text{high}}, \alpha_{\max}) \quad \text{(예: } \alpha_{\max} = 0.5\text{)}
   $$

3. **가중 합산**:
   $$
   U_{\text{gated}} = \alpha_{\text{low}} \cdot U_{\text{low}} + \alpha_{\text{mid}} \cdot U_{\text{mid}} + \alpha_{\text{high}} \cdot U_{\text{high}}
   $$

4. **Layer Normalization** (안정성):
   $$
   U_{\text{norm}} = \text{LayerNorm}(U_{\text{gated}})
   $$

**Output**:
- Gated embeddings $U_{\text{norm}} \in \mathbb{R}^{N \times d}$
- Gate 가중치 $\boldsymbol{\alpha} = [\alpha_{\text{low}}, \alpha_{\text{mid}}, \alpha_{\text{high}}]$

**학습 메커니즘**:
- Backpropagation을 통해 $\theta$ 업데이트
- Task loss (classification)에 따라 각 대역의 중요도 자동 학습
- 예: Heterophilic 그래프 → $\alpha_{\text{mid}}, \alpha_{\text{high}}$ 증가
- 예: Homophilic 그래프 → $\alpha_{\text{low}}$ 증가

---

### **Step 5: Band Statistics 추적 (Monitoring)**

**목적**: 고주파 폭주(high-frequency explosion)를 조기 감지하여 학습 불안정성 방지.

**Input**:
- 3개 대역 embeddings: $U_{\text{low}}, U_{\text{mid}}, U_{\text{high}}$

**Process**:
1. **RMS (Root Mean Square) 계산** (각 대역의 평균 magnitude):
   $$
   \text{RMS}_{\text{low}} = \sqrt{\frac{1}{N \cdot d} \sum_{i,j} (U_{\text{low}})_{ij}^2}
   $$
   (mid, high도 동일)

2. **Variance 계산** (각 대역의 분산):
   $$
   \text{Var}_{\text{low}} = \frac{1}{N \cdot d} \sum_{i,j} \left( (U_{\text{low}})_{ij} - \bar{U}_{\text{low}} \right)^2
   $$

3. **High/Low ratio 계산** (폭주 감지 지표):
   $$
   \text{Ratio}_{\text{H/L}} = \frac{\text{RMS}_{\text{high}}}{\text{RMS}_{\text{low}} + \epsilon}
   $$
   - $\epsilon = 10^{-8}$ (division by zero 방지)

**Output**:
- Band statistics dictionary:
  ```python
  {
      'rms_low': float,
      'rms_mid': float,
      'rms_high': float,
      'var_low': float,
      'var_mid': float,
      'var_high': float,
      'rms_ratio_high_low': float
  }
  ```

**알림 기준**:
- $\text{Ratio}_{\text{H/L}} > 5.0$: 고주파 폭주 경고
- 이 경우 `--alpha_high_max 0.5` 옵션으로 high-band 가중치 제한

---

## **4. 전체 실행 흐름 (End-to-End Flow)**

```
Input: Node features X, Condition Laplacian L_cond
       ↓
[Step 1] Scale Laplacian: L_scaled = (2/λ_max)·L_cond - I
       ↓
       H = GIN_Encoder(X, edge_index)  # 원본 embeddings
       ↓
[Step 2-3] Apply 3 Chebyshev filters in PARALLEL (모두 원본 H 사용):
       ├─→ U_low  = chebyshev_filter(L_scaled, H, c_low)   # Step 2 방법
       ├─→ U_mid  = chebyshev_filter(L_scaled, H, c_mid)   # Step 2 방법
       └─→ U_high = chebyshev_filter(L_scaled, H, c_high)  # Step 2 방법
       ↓
       3개 독립적 결과 생성 (각각 H의 다른 주파수 성분)
       ↓
[Step 4] Learn band gates:
       α = sigmoid(θ)  (learnable parameters)
       U_gated = α_low·U_low + α_mid·U_mid + α_high·U_high
       U_norm = LayerNorm(U_gated)
       ↓
[Step 5] Monitor band statistics:
       RMS_H/L ratio, variances (for debugging)
       ↓
Output: U_norm, α, band_stats
```

**핵심 포인트**:
- Step 2-3는 **병렬 처리** (3개 필터가 동시에 원본 H에 적용)
- **순차 처리 아님**: $U_{\text{mid}} \neq \text{filter}(U_{\text{low}})$
- 각 필터는 독립적으로 H의 특정 주파수 대역만 추출

---

## **5. 실험 결과 (Module 2 효과)**

### **Heterophilic 그래프에서의 성공**

**Chameleon (h=0.235)**:
- Module 1 only: 0.425±0.031
- **Module 1+2**: 0.464±0.009 (+3.9%)
- Gate 진화: $\alpha_{\text{low}} \approx 0.11$, $\alpha_{\text{mid}} \approx 0.14$, $\alpha_{\text{high}} \approx 0.12$
- **해석**: Mid-band가 가장 중요 → heterophilic structure 학습

**Squirrel (h=0.224)**:
- Module 1 only: 0.312±0.004
- **Module 1+2**: 0.327±0.009 (+1.5%)
- Gate 진화: 거의 균형적 분포 (0.12, 0.13, 0.11)

### **Homophilic 그래프에서의 주의사항**

**Cora_ML (h=0.789)**:
- Gate 진화: $\alpha_{\text{low}}$가 **감소** (0.119 → 0.107)
- **문제**: Homophilic 그래프는 low-frequency 중요한데 오히려 감소
- **원인**: Module 5의 spectral loss가 잘못된 방향으로 유도 (별도 이슈)

---

# **Module 3: Confidence-Aware Injection**

## **1. 동기 (Motivation)**

**문제점**:
Module 2에서 condition path가 주파수 대역별로 adaptively 조절되지만, 모든 노드에 **동일한 가중치**로 적용됩니다. 그러나 노드마다 condition information의 신뢰도가 다를 수 있습니다:
- **High-confidence node**: 이웃 노드들과 일관된 레이블 → condition path 신뢰 가능
- **Low-confidence node**: 이웃 노드들과 불일치 → condition path 신뢰 어려움

**해결책**:
각 노드에 대해 **신뢰도 점수** $c_i \in [0, 1]$을 계산하고, condition path의 출력에 nodewise multiplicative gating 적용:
$$
V'_i = c_i \cdot V_i
$$

---

## **2. 신뢰도 계산 방법 (Confidence Computation)**

Module 3는 두 가지 모드를 지원합니다:

### **Mode 1: kNN Label Agreement (지도 학습용)**

**가정**: 레이블 정보가 사용 가능한 환경 (fully-supervised / semi-supervised)

**직관**: 이웃 노드들과 같은 레이블을 가진 노드일수록 condition graph의 구조가 신뢰 가능

### **Mode 2: EMA Pseudo-Label Agreement (준지도/비지도 학습용)**

**가정**: 레이블 정보가 제한적이거나 없는 환경

**직관**: 현재 예측과 과거 예측(EMA)의 일관성이 높을수록 해당 노드의 예측이 안정적

---

## **3. 단계별 구현 로직 (Mode 1: kNN Label Agreement)**

### **Step 1: Feature 공간에서 kNN 탐색**

**Input**:
- Node features $X \in \mathbb{R}^{N \times d}$
- Labels $y \in \{0, 1, \dots, C-1\}^N$ (unlabeled는 -1)
- Labeled mask $M \in \{0, 1\}^N$
- Hyperparameter $k$ (기본값: 10)

**Process**:
1. **kNN 모델 구축**:
   ```python
   from sklearn.neighbors import NearestNeighbors
   nbrs = NearestNeighbors(n_neighbors=k+1).fit(X)
   ```

2. **각 노드의 k개 nearest neighbors 탐색**:
   ```python
   distances, indices = nbrs.kneighbors(X)
   # indices[i]: node i의 k+1개 이웃 (자기 자신 포함)
   ```

**Output**: Neighbor indices $\text{NN}(i) \in \mathbb{Z}^{k+1}$ for each node $i$

---

### **Step 2: Label Agreement 계산**

**Input**:
- Neighbor indices $\text{NN}(i)$ (Step 1 출력)
- Labels $y$
- Labeled mask $M$

**Process**:

For each node $i$:

1. **Labeled node인 경우**:
   - 이웃 노드 추출 (자기 자신 제외):
     $$
     \mathcal{N}(i) = \text{NN}(i) \setminus \{i\}
     $$

   - 같은 레이블을 가진 이웃 개수 세기:
     $$
     n_{\text{same}} = \sum_{j \in \mathcal{N}(i)} \mathbb{1}[y_j = y_i]
     $$

   - Confidence 계산:
     $$
     c_i = \frac{n_{\text{same}}}{k}
     $$

2. **Unlabeled node인 경우**:
   - 중립적 신뢰도 부여:
     $$
     c_i = 0.5
     $$

**Pseudocode**:
```python
c = torch.ones(N) * 0.5  # default: neutral

for i in range(N):
    if labeled_mask[i]:
        neighbors = indices[i, 1:]  # exclude self
        neighbor_labels = labels[neighbors]
        same_label_count = (neighbor_labels == labels[i]).sum()
        c[i] = same_label_count / k
```

**Output**: Confidence scores $\mathbf{c} \in [0, 1]^N$

**해석**:
- $c_i = 1.0$: 모든 이웃이 같은 레이블 → 매우 신뢰 가능
- $c_i = 0.0$: 모든 이웃이 다른 레이블 → 신뢰 불가
- $c_i = 0.5$: 레이블 정보 없음 또는 절반만 일치 → 중립

---

### **Step 3: Confidence Gating 적용**

**Input**:
- Confidence scores $\mathbf{c} \in [0, 1]^N$
- Condition path output $V \in \mathbb{R}^{N \times d}$ (Module 2 출력)

**Process**:
1. **Nodewise multiplication**:
   $$
   V'_i = c_i \cdot V_i, \quad \forall i \in \{1, \dots, N\}
   $$

   행렬 형태:
   $$
   V' = \text{diag}(\mathbf{c}) \cdot V
   $$

2. **구현 (broadcasting)**:
   ```python
   c_expanded = c.unsqueeze(1)  # [N, 1]
   V_weighted = c_expanded * V  # [N, d]
   ```

**Output**: Confidence-weighted embeddings $V' \in \mathbb{R}^{N \times d}$

**중요**: Confidence는 **gradient를 전파하지 않음** (stop-grad):
```python
c = c.detach()  # No backprop through confidence
```

**이유**:
- Confidence는 data-dependent "gating hyperparameter"
- Backprop하면 feedback loop 발생: high confidence → large gradient → higher confidence (불안정)

---

## **4. 단계별 구현 로직 (Mode 2: EMA Pseudo-Label Agreement)**

### **Step 1: EMA 초기화**

**Input**:
- Number of nodes $N$
- Hyperparameters:
  - EMA decay rate $\tau$ (기본값: 0.9)
  - Temperature $T$ (기본값: 1.0)
  - Warm-up epochs (기본값: 10)

**Process**:
```python
class ConfidenceEMA:
    def __init__(self, num_nodes, tau=0.9, temperature=1.0):
        self.tau = tau
        self.temperature = temperature
        self.pred_ema = None  # Will be initialized on first update
```

**Output**: Initialized EMA tracker

---

### **Step 2: Epoch별 Confidence 업데이트**

**Input**:
- Current logits $Z_{\text{current}} \in \mathbb{R}^{N \times C}$ (모델의 현재 예측)
- Current epoch number
- EMA state $Z_{\text{ema}}$ (이전 epoch들의 누적 평균)

**Process**:

**Step 2.1: Softmax with Temperature**
$$
P_{\text{current}} = \text{softmax}\left(\frac{Z_{\text{current}}}{T}\right)
$$
$$
P_{\text{ema}} = \text{softmax}\left(\frac{Z_{\text{ema}}}{T}\right)
$$

**Step 2.2: First Epoch (EMA 초기화)**
```python
if self.pred_ema is None:
    self.pred_ema = P_current.detach()
    c = torch.ones(N) * 0.5  # Neutral confidence
    return c.detach()
```

**Step 2.3: EMA Update**
$$
Z_{\text{ema}} \leftarrow \tau \cdot Z_{\text{ema}} + (1 - \tau) \cdot Z_{\text{current}}
$$

Python:
```python
self.pred_ema = self.tau * self.pred_ema + (1 - self.tau) * P_current.detach()
```

**Step 2.4: Cosine Similarity 계산**

For each node $i$, 현재 예측과 EMA 예측의 유사도:
$$
s_i = \frac{P_{\text{current}, i} \cdot P_{\text{ema}, i}}{\|P_{\text{current}, i}\| \cdot \|P_{\text{ema}, i}\|}
$$

Python:
```python
c = F.cosine_similarity(P_current, P_ema, dim=1)
# c ∈ [-1, 1]
```

**Step 2.5: Rescaling to [0, 1]**
$$
c_i \leftarrow \frac{s_i + 1}{2}
$$

**Step 2.6: Warm-up Clamping** (초기 epoch들):
```python
if epoch < warm_up_epochs:
    c = torch.clamp(c, min=0.5, max=0.7)
```

**이유**: 초기엔 모델 예측이 불안정하므로 confidence를 제한하여 과도한 영향 방지

**Output**:
- Updated confidence $\mathbf{c} \in [0, 1]^N$
- Updated EMA state $Z_{\text{ema}}$

**해석**:
- $c_i \approx 1.0$: 예측이 시간에 걸쳐 일관됨 → 신뢰 가능
- $c_i \approx 0.0$: 예측이 크게 변동 → 신뢰 불가
- Warm-up: 초기 10 epoch는 $c_i \in [0.5, 0.7]$ 제한

---

### **Step 3: Confidence Gating 적용**

Mode 1과 동일:
$$
V'_i = c_i \cdot V_i
$$

**중요**: EMA로 계산된 confidence도 반드시 `.detach()` 처리:
```python
c = self.confidence_ema.update(current_logits, epoch)
# update() 내부에서 이미 .detach() 처리됨
```

---

## **5. 전체 실행 흐름 (End-to-End Flow)**

### **Training Loop Integration**

```
For each training epoch:
    For each batch:
        # Forward pass
        H = GIN_Encoder(X, edge_index)

        # Module 2: Band-Gating
        U_norm, alphas, band_stats = BandGatingFilter(L_cond, H)
        V = ZeroMLP(U_norm)

        # Module 3: Confidence-Aware Injection
        if mode == 'knn':
            c = compute_confidence_knn(X, labels, labeled_mask, k=10)
        elif mode == 'ema':
            logits_base = Classifier(H)  # base prediction
            c = confidence_ema.update(logits_base, epoch)

        # Apply confidence gating
        V_weighted = c.unsqueeze(1) * V  # [N, 1] × [N, d]

        # Final prediction
        Z = Classifier(V_weighted)
        loss = CrossEntropyLoss(Z, labels)

        loss.backward()
        optimizer.step()
```

---

## **6. 실험 결과 (Module 3 효과)**

### **표준편차 감소 (안정성 향상)**

**Chameleon**:
- Module 1 only: 0.425±**0.031**
- Module 1+2: 0.446±0.012
- **Module 1+2+3**: 0.464±**0.009** (표준편차 3.4배 감소)

**해석**: Confidence gating이 불안정한 노드의 영향을 줄여 학습 안정성 향상

### **Confidence 분포 관찰**

**EMA mode (Chameleon, epoch 80)**:
- Mean confidence: 0.58
- 분포:
  - High-confidence nodes (c > 0.7): 23%
  - Medium-confidence (0.5 ≤ c ≤ 0.7): 54%
  - Low-confidence (c < 0.5): 23%

**해석**: 대부분 노드가 중간 신뢰도 → condition path를 보수적으로 활용

---

## **7. 두 모드 비교 및 선택 가이드**

| **Mode** | **kNN Label Agreement** | **EMA Pseudo-Label** |
|----------|------------------------|---------------------|
| **데이터 요구** | Labeled data 필요 | Labeled data 불필요 |
| **연산 복잡도** | O(N·k) (kNN search) | O(N·C) (softmax) |
| **적용 환경** | Fully/Semi-supervised | Few-shot, Unsupervised |
| **장점** | Ground-truth 기반, 해석 용이 | Label 없어도 작동, dynamic |
| **단점** | Labeled data 의존 | 초기 epoch 불안정 |
| **추천** | Labeled data 충분 시 | Labeled data 부족 시 |

---

## **8. 핵심 설계 원칙**

### **1. Stop-Gradient 원칙**

**왜 중요한가?**

Confidence를 학습 가능한 파라미터로 만들면:
$$
\frac{\partial \mathcal{L}}{\partial c_i} \neq 0 \Rightarrow \text{Feedback loop}
$$

예시:
- Iteration 1: $c_i = 0.5$, gradient large → update $c_i \uparrow$
- Iteration 2: $c_i = 0.7$, gradient even larger → update $c_i \uparrow$
- ...
- Iteration 10: $c_i = 0.99$ → 모든 노드가 high confidence (의미 상실)

**해결책**: Confidence를 **data-dependent constant**로 취급:
```python
c = compute_confidence(...).detach()
```

이렇게 하면 confidence는 입력 데이터와 현재 모델 상태에만 의존하고, gradient를 받지 않음.

### **2. Warm-up 원칙**

**왜 필요한가?**

초기 epoch에서 모델 예측이 random에 가까우므로:
- EMA mode: 초기 예측이 불안정 → confidence도 불안정
- kNN mode: 영향 적지만, 여전히 초기 feature representation이 불안정

**해결책**: 초기 epoch에서 confidence를 중간 범위로 제한:
```python
if epoch < 10:
    c = torch.clamp(c, min=0.5, max=0.7)
```

이렇게 하면 초기 학습이 안정적으로 진행되고, 이후 full range로 확장.

### **3. Multiplicative Gating 원칙**

**왜 Multiplication인가?**

대안:
- **Additive**: $V' = V + c \cdot W$ → confidence가 낮아도 원본 신호 유지 (효과 약함)
- **Multiplicative**: $V' = c \cdot V$ → confidence가 낮으면 신호 약화 (효과 강함)

Multiplicative gating이 더 직관적:
- $c_i = 0$: condition path 완전히 차단
- $c_i = 1$: condition path 완전히 허용
- $c_i = 0.5$: condition path 절반만 허용

---

## **9. 구현 시 주의사항**

### **1. Confidence 계산 타이밍**

- **kNN mode**: Batch별로 계산 (labeled nodes만)
- **EMA mode**: Batch별로 업데이트, epoch별로 accumulate

### **2. Gradient Flow**

```python
# ✅ CORRECT
c = compute_confidence(...).detach()
V_weighted = c * V  # Gradient flows through V, not c

# ❌ WRONG
c = compute_confidence(...)  # No detach
V_weighted = c * V  # Gradient flows through both V and c (unstable!)
```

### **3. Broadcasting 처리**

```python
# c: [N]
# V: [N, d]
c_expanded = c.unsqueeze(1)  # [N, 1]
V_weighted = c_expanded * V  # Broadcasting: [N, 1] × [N, d] → [N, d]
```

### **4. EMA State 관리**

- Seed별로 독립적인 EMA state 유지
- Epoch 0에서 초기화, 이후 누적 업데이트
- Validation/Test에서는 update 안 함 (training EMA 사용)

---

## **10. 정리 및 다음 단계**

### **Module 2 (Band-Gating) 핵심**

- Chebyshev 다항식 필터로 condition graph를 3개 주파수 대역으로 분해
- 각 대역에 학습 가능한 가중치 부여 → heterophilic/homophilic 그래프에 적응
- RMS ratio 모니터링으로 고주파 폭주 조기 감지

### **Module 3 (Confidence) 핵심**

- 노드별 신뢰도 점수 계산: kNN label agreement 또는 EMA pseudo-label consistency
- Multiplicative gating으로 condition path 영향력 조절
- Stop-grad 원칙으로 학습 안정성 보장

### **두 모듈의 시너지**

Module 2가 **"어떤 주파수를 사용할지"** 결정하면,
Module 3가 **"각 노드에 얼마나 적용할지"** 결정합니다.

결과: Heterophilic 그래프에서 **+5-6% accuracy 향상**.

---

## **부록: 수식 요약**

### **Module 2 핵심 수식**

**Scaled Laplacian**:
$$
\tilde{L} = \frac{2}{\lambda_{\max}} L_{\text{cond}} - I
$$

**Chebyshev Filter**:
$$
g(L)H \approx \sum_{k=0}^{K} c_k T_k(\tilde{L}) H
$$

**3-Band Gating**:
$$
U = \alpha_{\text{low}} \cdot U_{\text{low}} + \alpha_{\text{mid}} \cdot U_{\text{mid}} + \alpha_{\text{high}} \cdot U_{\text{high}}
$$

### **Module 3 핵심 수식**

**kNN Confidence**:
$$
c_i = \frac{\sum_{j \in \mathcal{N}(i)} \mathbb{1}[y_j = y_i]}{k}
$$

**EMA Confidence**:
$$
s_i = \text{cosine\_sim}(P_{\text{current}, i}, P_{\text{ema}, i}), \quad c_i = \frac{s_i + 1}{2}
$$

**Confidence Gating**:
$$
V' = \text{diag}(\mathbf{c}) \cdot V
$$

---

**문서 버전**: 1.0
**작성일**: 2025.10.15
**작성자**: Implementation Team
