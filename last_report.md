# 25.10.02 - REPORT
### **1. 실험 결과 요약**

A : GraphControl(GIN) - Binary adj(원본)
B : GraphControl(GIN) - continuous soft-kernel condition graph

|  | A | B  | B - A |
| --- | --- | --- | --- |
| Chameleon | 0.41184 ± 0.03213 | 0.42502 ± 0.03109 | 0.01318 |
| Actor | 0.26712 ± 0.00743 | 0.25894 ± 0.00774 | -0.00818 |
| Squirrel | 0.26648 ± 0.013356 | 0.31202 ± 0.00387 | 0.04554 |
| Photo | 0.89516 ± 0.00603 | 0.91092 ± 0.00547 | 0.01576 |
| DBLP | 0.80954 ± 0.00232 | 0.81188 ± 0.00240 | 0.00234 |
| Cora_ML | 0.79614 ± 0.00755 | 0.80304 ± 0.00493 | 0.0069 |

---

### **2. 방법 (2)**  연속형 유사도 행렬 **기반 PE 사용** 설명

Condition generation파트에서 threshold 기반 adj matrix 대신 연속형 유사도 행렬(Continuous similarity matrix) 사용. 

**Why:** feature similarity를 threshold값으로 0/1 결정하면, ‘조금 비슷함’과 ‘매우 비슷함’이 동등하게 취급됨. 연속 가중치면 similarity의 강도가 남기 때문에 더 정교한 control이 가능할 것.

### **단계별 구현 로직**

### 1. 연속형 유사도 행렬 생성

- **Input**: 노드 feature $X \in \mathbb{R}^{N \times d}$
- **Process**:
    - 노드 쌍 similarity 계산 ( $S_{ij}$ )
    - 원소가 Non-negative가 되게 보장:  $S \leftarrow \max(0, S) \text{ or } (S+1)/2$
    - Self-loop 제거
    - (Optional) 유사도 계산 시 대안적으로 kernel 함수 사용 가능함 (RBF 등)
- **Output**: 유사도 행렬 $S \in [0,1]^{N \times N}$

---

### 2. 희소화(Sparisificaiton)

- **Input**: 유사도 행렬 $S$
- **Process**:
    - 각 row별로 top-k 유사도인 원소만 보존하고 나머지는 제거함. (sparsity를 위해서)
    - 대칭화 수행:
    
    $$
    [
    W = \frac{\text{topk}(S) + \text{topk}(S)^\top}{2}
    ]
    $$
    
- **Output**: 희소화 and 대칭화된 가중치 행렬 $W$

---

### 3. 정규화(Normalization)

- **Input**: Sparse weighted adjacency ($W$).
- **Process**:
    - Degree 행렬 $D$계산
    - Symmetric Normalization 수행 :
        
        $$
        [
        \hat{W} = D^{-1/2} W D^{-1/2}
        ]
        $$
        
- **Output**: 정규화된 가중치 행렬 ($\hat{W}$).

---

STEP 4, 5는 기존 Condition generation과 동일한 방법을 따른다.

### 4. Laplacian 생성

- **Input**: 정규화된 가중치 행렬 ($\hat{W}$)
- **Process**:
    - Condition Laplacian 계산
    
    $$
    L_{\text{cond}} = I - \hat{W}
    $$
    
- **Output**: Condition Laplacian $L_{\text{cond}}$
- 주의 - eigenvalues의 범위 체크 : $0 \leq \lambda_{\max}(L_{\text{cond}}) \leq 2 + \varepsilon$