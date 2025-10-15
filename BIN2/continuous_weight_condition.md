# 4) 연속 가중치 그래프를 만들 때의 실무 레시피

## 1. 유사도 행렬 계산

- 기본: cosine similarity $S_{ij} = \frac{x_i^\top x_j}{\|x_i\|\|x_j\|}$

- 음수 방지(비음수 필요): $S \leftarrow \max(0, S)$ 또는 $\frac{S+1}{2}$로 shift.

- 대각 0으로 설정(자기 연결 제거).

- 대안 커널: **RBF** $S_{ij} = \exp(-\|x_i - x_j\|^2/\sigma_i\sigma_j)$ (Self-tuning σ 권장: median 거리 기반).

## 2. 희소화(Sparsify)

- 각 행에서 **row-wise top-k** 유지(예: $k = \lfloor 0.5 \log N \rfloor$).

- **상호 kNN(mutual kNN)**로 대칭화: $W = \frac{\text{topk}(S) + \text{topk}(S)^\top}{2}$.

## 3. 정규화

- 행 합 1로 L1 정규화(혹은 degree 정규화) 후,

- Symmetric Normalization $\hat{W} = D^{-1/2}WD^{-1/2}$ (여기서 $D = \text{diag}(W\mathbf{1})$).

- 필요 시 스케일 클리핑(상한 $\tau$)으로 가중치 과대 집중 방지.

## 4. 라플라시안 구성

- $L_{\text{cond}} = I - \hat{W}$.

- 수치 안전장치: $L_{\text{cond}} \leftarrow L_{\text{cond}} + \epsilon I$ ($\epsilon \sim 10^{-5}$)로 고유분해 안정화.

## 5. 점검(quick sanity checks)

- $\lambda_{\max}(L_{\text{cond}}) \leq 2$ 내외인지, 음수 고유값 없는지.

- degree 분포 치우침(허브) 심하면 **k 조정**·row norm 재결검.