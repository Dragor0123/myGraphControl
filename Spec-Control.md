# Spec-Control - GraphControl를 안정화·일반화한 경량 컨트롤 튜닝 설계
# Section 1.
목표:
1. Homophilic/Non-homophilic, High/Low-conductance 그래프 모두에 안전하게 성능 향상
2. 적은 label, 적은 시간으로 검증 가능
3. 기존 GCC/GraphControl 파이프라인과 호환

실험 GPU 환경: 6x RTX 4090

---

## A. 핵심 아이디어(요약)

1. **Soft-Kernel Condition(무임계·가중 그래프)**
   기존 GraphControl의 이진 임계값 조건 그래프를 폐기하고, **연속 가중치 조건 그래프** $W_{cond}$만 사용. 각 노드의 feature 유사도 행렬 $S$에서 **row-wise top-k**만 남기고(희소화), **대칭화+정규화**하여 라플라시안 왜곡을 최소화. (threshold 부작용 제거)

2. **밴드-게이팅 제어(스펙트럴 컨트롤)**
   Zero-MLP 앞뒤에 **Chebyshev 필터뱅크** $\{g_b(L)\}$를 얹어 저/중/고주파 3-밴드로 분해하고, 밴드별 게이트 $\alpha_b \in [0,1]$를 학습. 컨디션 경로는 $\sum_b \alpha_b g_b(L_{cond})$로 통과 → **데이터가 필요로 하는 주파수만 선택적으로 주입**.

3. **신뢰도 가중 컨트롤(Confidence-Aware)**
   노드별 **컨디션 신뢰도** $c_i$를 계산(예: k-NN feature 일치율, pseudo-label agreement, 또는 feature-label MI proxy). 컨디션 주입량을 $c$-가중으로 조절 → **속성 신호가 불량한 구간의 역전파 억제**.

4. **Adapter/LoRA로 본체 보존(Trust-Region 미세조정)**
   Base 인코더(GIN)엔 **LoRA/Adapter**만 부착해 $|\Delta W|$를 제한, Catastrophic Forgetting 방지. (초기 단계는 완전 freeze)

5. **정렬·안정화 손실**
   - **Task Loss** $\mathcal{L}_{cls}$: CE
   - **Consistency** $\mathcal{L}_{cons}$: 본체 단독 출력 vs 컨트롤 출력의 불필요한 괴리를 규제(과제 정보가 있을 때만 벌점 완화)
   - **Spectral Alignment** $\mathcal{L}_{spec}$: 로짓의 라플라시안 에너지 $E_b=|g_b(L_{base})Z|_F^2$와 $E_b^{cond}=|g_b(L_{cond})Z|_F^2$의 **밴드별 편차**를 완만히 제약(조건 신호가 구조와 정반대로 끌고 갈 때 과주입 방지).
   - **LoRA Regularizer** $\mathcal{L}_{lora}=|\Delta W|_F^2$.

> 배경: GCC는 **구조 전용 사전학습(GIN, Laplacian pos-emb)**을 통해 전이 가능성을 확보했고, GraphControl은 **Zero-MLP로 조건을 점진 주입**한다는 큰 그림이 있어. 위 1)~5)는 그 두 축을 **연속 가중·스펙트럴·신뢰도**로 정교화한 버전.

---

## B. 모델 수식(간결)

- **Base 인코더(사전학습 재사용)**: $H=f_{\theta}(X;A)$, GIN 4–5층. GCC식 pos-emb를 그대로 입력으로 사용 가능.

- **컨디션 경로**:
  - 조건 그래프: $S=\text{sim}(X,X) \rightarrow \tilde{S}=\text{topk\_sparsify}(S) \rightarrow W_{cond}=\text{sym\_norm}(\tilde{S})$
  - 밴드 분해: $U_b=g_b(L_{cond}) H$ (Chebyshev K=3~5)
  - Zero-MLP: $V = \text{ZMLP}(\sum_b \alpha_b U_b)$
  - 신뢰도 게이팅: $V' = C \odot V$ where $C=\text{diag}(c_i)$

- **출력 결합**: $Z = f_{\theta}(X;A) + \text{Adapter}(V')$

- **최종 손실**:

$$
\mathcal{L}=\underbrace{\mathcal{L}_{cls}(Z,y)}_{\text{task}} + \lambda_{cons}|\text{stopgrad}(f_{\theta})-Z|_2^2 + \lambda_{spec}\sum_b (E_b - E_b^{cond})^2 + \lambda_{lora}|\Delta W|_F^2
$$

---

## C. 학습 스케줄(짧게 확실하게)

- **Phase-1 (Warm-Freeze)**: base 완전 freeze, **컨디션 경로(밴드 게이트·Z-MLP·Adapter)만 학습**.
- **Phase-2 (Top-Unfreeze w/ LoRA)**: Base 상위 1–2층만 LoRA로 unfreeze.
- **Phase-3 (선택)**: Few-shot이면 Prompt-Tuning 전환(learnable graph prompt 2–4개만 추가), 컨디션 경로 그대로 활용.

---

## D. 벤치마크 & 가설

### D-1. 데이터셋(작지만 성질 다양)

- **Homophily(속성 강):** Cora_ML, Amazon-Photo, DBLP, Coauthor-Physics
- **Heterophily(엣지 신호 약/역):** Chameleon, Squirrel
- **Non-attributed:** USA-Airport (특징 없음 → Node2Vec 임베딩으로 조건 생성)

> 위 세트는 GraphControl, GCC와 겹치는 공개 벤치로 **재현성·전이성**이 좋음.

### D-2. 베이스라인

1. **GIN(A,X) from scratch**
2. **GCC + Freeze**(구조 전용)
3. **GraphControl(원문) + Threshold 조건**
4. **Spec-Control(우리 방법)**
5. **Ablations:**
   - (a) Soft-Kernel → Threshold로 교체
   - (b) 밴드 게이트 제거(단일 게이트)
   - (c) 신뢰도 게이트 제거
   - (d) LoRA 제거(풀-튜닝)
   - (e) Spectral-loss 제거

### D-3. 가설

- **H1**: Soft-Kernel(+top-k) > Threshold(이진) — 전 데이터 평균 정확도 상승.
- **H2**: 밴드-게이팅이 **heterophily**에서 유의미하게 우세.
- **H3**: 신뢰도 가중은 **속성 품질 편차**가 큰 세트에서 **음전이 감소**.
- **H4**: LoRA로 본체 보존 시 적은 라벨 세팅에서 과적합 감소.

---

## E. 실행 계획(6×4090, ≤16h 고려)

### E-1. 공통 설정

- 프레임워크: PyTorch + PyG, DDP(6GPU).
- 인코더: GIN(5층, 64h) — GCC/GraphControl와 호환.
- Optim: AdamW, One-Cycle 또는 Cosine, wd=1e-4.
- Early-Stop: 50-epoch patience.
- Shot 설정: **Standard(라벨 60/20/20)** + **Few-shot(각 클래스 5/10 샷)**.
- 시드: 5개(평균±표준편차).
- 로깅: wandb 또는 tensorboard + 각 밴드 에너지 $E_b$ 추적.

### E-2. 데이터별 빠른 프로토콜

- **Cora_ML / Photo / DBLP / Physics / Chameleon / Squirrel / USA-Airport**
  - 각 데이터: Phase-1 60–120 epoch, Phase-2 40–80 epoch (Early-Stop 가능)
  - Few-shot: Phase-1 40–80 epoch, Phase-3 Prompt-tuning 40 epoch

> 데이터가 소형이어서 멀티GPU 데이터 병렬보다 **실험 동시 다중 런**이 효율적. 6장의 GPU에 **데이터셋×조건(A/B 실험)**을 병렬 배치.

### E-3. 하이퍼 기본값(시작점)

- **top-k** = $\lfloor 0.5 \log N \rfloor$ (노드당)
- **밴드** = 3 (low/mid/high), **Cheb-K**=3
- $\lambda_{cons}=0.1, \lambda_{spec}=10^{-3}, \lambda_{lora}=10^{-4}$
- **신뢰도** $c_i$: 
  - (i) kNN 레이블 일치율(슈퍼바이즈드)
  - 라벨 없으면 (ii) pseudo-label EMA 일치율로 대체
- **LoRA rank**=4, 드롭아웃 0.05

---

## F. 평가 지표 & 분석

- **정확도/마이크로-F1**(노드 분류), 5시드 평균±표준편차.
- **음전이 비율(%)**: 컨트롤 주입 시 악화된 노드 비율(클래스별 집계).
- **스펙트럴 프로파일**: $E_b$ 변화(밴드별), heterophily에서 고주파가 과도하게 커지지 않는지 확인.
- **Ablation 승패 매트릭스**: 각 ablation 대비 승률(데이터×시드).
- **통계**: paired t-test (p<0.05), Cohen's d.

---

## G. 실패 방지 장치 & 트러블슈팅

- 컨디션 과주입 시: $\alpha_b$에 **sigmoid-온도**(초기 편향 ↓), $\lambda_{cons}$ 일시 상향.
- 학습 정체 시: Z-MLP에 **LayerNorm** 삽입, 게이트 초기값 $\alpha_b$=0.1.
- 신뢰도 노이즈: pseudo-label EMA τ↑, kNN k=10→20로 완화.
- heterophily 급감: high-band 게이트 상한 0.5 클리핑.

---

## H. 왜 이게 "짧은 시간에" 설득력 있는가

- **사전학습 재활용**: GCC 스타일의 구조 사전학습 가정과 완전히 호환(기존 pos-emb/GIN 그대로). **무거운 pretrain 없이** fine/prompt-tuning만으로 검증.
- **추가 파라미터 작음**: 밴드 게이트·Z-MLP·LoRA만 늘어, 파라미터·메모리·학습시간 부담이 작다.
- **데이터 셋 구성**이 **동류/비동류/무속성**을 골고루 커버 → 짧은 시간에 일반화 여부를 가설 수준에서 판정.

---

## I. 결과가 이렇다면 해석은?

- **Spec-Control ≫ GraphControl(원본)**: Soft-Kernel & 밴드-게이팅이 임계값·단일 주입의 부작용을 대부분 제거.
- **heterophily에서 이득↑**: high-band를 "조절해서" 쓰는 게 포인트.
- **Few-shot에서 이득↑**: 신뢰도 가중+LoRA로 **안전한 소파라미터 튜닝**이 가능.

------
# Section 2.
## 지금까지 작업된 상황
✅ Soft-Kernel Condition 구현/통합 완료: cosine → row-top-k → mutual-kNN → sym-norm → $L_{cond}$ → eig/pos-emb + sanity-check($\lambda_{max}$)까지 굴러감.

✅ 실험 1차 결과: heterophilic(Chameleon, Squirrel)와 homophilic(Photo, DBLP, Cora_ML)에서 전반적 개선, Actor만 소폭 하락. (최하단 표 참고)

✅ 런타임·로깅 체계화: 플래그(--continuous), k 설정, 스펙트럼 로그($\lambda_{min} / \lambda_{max} $)까지 마련.


➡️ 즉, Spec-Control의 **핵심 1번(Soft-Kernel)**은 실전 검증을 이미 통과. 이제 **2~5번(밴드-게이팅, 신뢰도 가중, LoRA/Adapter, 정렬·안정화 손실)**을 얹어 완성형 Spec-Control로 끌어올리면 됨.

---
## 바로 할 일(우선순위 순)

## P1) 밴드-게이팅(Chebyshev filter bank) 붙이기

**목표**: $H=f_\theta(X;A)$를 $g_b(L_{\text{cond}})$로 저/중/고 3밴드 분해한 뒤, $\alpha_b\in[0,1]$ 게이트로 가중합 → Zero-MLP 진입.

- 구현 포인트:
  - Cheb-K=3로 시작. $g_b(L)H$는 PyG의 ChebConv 구현 참고해서 "필터만" 사용.
  - 게이트 $\alpha_b$는 learnable scalar 3개(sigmoid), **초기값 0.1**.
  - Zero-MLP 앞뒤 **LayerNorm** 1줄씩 넣어 초기 수렴 안정화.

- 빠른 단위 테스트:
  - 게이트가 0일 때 기존 Continuous와 동일 출력인지 체크.
  - 학습 5 epoch만 돌려도 $\alpha_b$가 0.1→0.1x로 "움직이는지" 로깅.

## P2) 신뢰도 가중(Confidence-Aware)

**목표**: 노드별 $c_i$로 컨디션 주입량 제어 → 잡음구간 과주입 방지.

- 구현(빠른 버전):
  - **슈퍼바이즈드 세팅**: 라벨 있는 노드에 한해 kNN(feature) 기반 neighbor label agreement(0~1).
  - **Few-shot/라벨 희소**: EMA pseudo-label 일치율(이전 epoch 예측과 현재 예측 일치 비율).
  - $V' = c \odot V$로 적용, $c$는 stop-grad(역전파 막기)로 시작.

- 체크:
  - class별 평균 $c$ 히스토그램 로깅.
  - Actor에서 $c$ 분포가 낮게 깔리는지 관찰(문제탐지 포인트).

## P3) LoRA/Adapter 추가(Trust-Region)

**목표**: Base(GIN) 보존하면서 상층만 **저랭크 업데이트**.

- 구현:
  - GIN 상위 1~2층 Linear에 LoRA rank=4 부착(알파=1.0, dropout 0.05).
  - **Phase-1** freeze(컨디션 경로만 학습) → **Phase-2**에서 LoRA 활성화.

- 체크:
  - 파라미터 증가량(%)와 step-time 영향 로그.
  - 과적합 감소(Train-Val gap) 확인.

## P4) 정렬·안정화 손실 묶음

**목표**: 무분별한 괴리/과주입 방지.

$$\mathcal{L} = \mathcal{L}_{cls} + \lambda_{cons}|\text{stopgrad}(Z_{\text{base}})-Z|^2 + \lambda_{spec}\sum_b (E_b-E_b^{cond})^2 + \lambda_{lora}|\Delta W|_F^2$$

기본값: $\lambda_{cons}=0.1$, $\lambda_{spec}=10^{-3}$, $\lambda_{lora}=10^{-4}$

---

# 16시간 실행 플랜(6×4090 동시 배치)

## 타임박스

- **H0–H2**: P1(밴드-게이팅) + 스모크 테스트(Chameleon, Photo)
- **H2–H5**: P2(신뢰도) + 단기 40epoch 런(Chameleon, Squirrel, Photo, Actor)
- **H5–H8**: P3(LoRA) 붙고 Phase-1/2 짧게 40+40epoch, Early-Stop=10
- **H8–H14**: **메인 실험** 병렬 6way
  - GPU1: Chameleon (Spec-Control full)
  - GPU2: Squirrel (full)
  - GPU3: Photo (full)
  - GPU4: DBLP (full)
  - GPU5: Cora_ML (full)
  - GPU6: **Actor (커널 교체 A/B)** → cosine vs RBF(self-tuning σ)
- **H14–H16**: 통계/요약 스크립트 돌려 표·그래프 뽑기(정확도, 음전이율, $\alpha_b$·$E_b$ 트렌드)

## 러너블 구성(예시 커맨드)

```bash
# 기본 Spec-Control(full): band + conf + LoRA + losses
python run.py --dataset Chameleon --seeds 0 1 2 3 4 \
  --continuous --band_gate --cheb_k 3 \
  --confidence knn --cons_w 0.1 --spec_w 1e-3 \
  --lora --lora_rank 4 --phase1 80 --phase2 60

# Actor: 커널 A/B 비교
python run.py --dataset Actor --seeds 0 1 2 3 4 \
  --continuous --kernel cosine --band_gate --confidence ema --lora
python run.py --dataset Actor --seeds 0 1 2 3 4 \
  --continuous --kernel rbf --self_tune_sigma median --band_gate --confidence ema --lora
```

---

# Actor 특화 단기 대응(성능 역전 방지)

1. **커널 교체**: cosine→**RBF(self-tuning σ)**
2. **k 상향**: $k = \max(10,\lfloor0.5\log N\rfloor)$ → +10~+20로 스윕
3. **Feature 표준화**: z-score 정규화 후 유사도 계산
4. **하이밴드 클립**: $\alpha_{\text{high}}\le 0.5$ 상한
5. **consistency 가중↑**: $\lambda_{cons}=0.2$로 일시 상향

---

# 최소 보고서 산출(이번 러닝 후 바로 낼 수 있는 것)

- **표 1**: **정확도(±sd)** — baseline vs Spec-Control(full)
- **표 2**: **ablation 승률** — (no-band / no-conf / no-LoRA / no-spec) 대비
- **그래프 A**: **밴드 게이트** $\alpha_b$ 학습 곡선(Chameleon, Squirrel, Actor)
- **그래프 B**: **밴드 에너지** $E_b$ 변화(전/후 비교)
- **표 3**: **음전이율(%)** — 클래스별 악화 노드 비율
- **문장 3줄**: Actor의 커널/하이퍼 변화에 따른 리커버리 요약

---

# 체크리스트(짧게)

- [ ] Cheb 필터 3밴드 + 게이트(초기 0.1)
- [ ] Confidence $c_i$ (knn/ema) + stop-grad
- [ ] LoRA rank=4 상층 적용, Phase-1/2 스케줄
- [ ] 손실 4종 묶음 + 로깅($\alpha_b$, $E_b$, $\lambda_{\max}$)
- [ ] Actor 전용 RBF 플래그/표준화/하이밴드 상한