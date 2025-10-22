  📊 문서 하이라이트

  Module 2 핵심 공식

  Scaled Laplacian:
  L_scaled = (2/λ_max)·L_cond - I

  3-Band Gating:
  U = α_low·U_low + α_mid·U_mid + α_high·U_high

  초기값: α ≈ 0.12 (모든 대역 균등)
  학습 후: Heterophilic → α_mid 증가, Homophilic → α_low 증가

  Module 3 핵심 공식

  kNN Mode:
  c_i = (같은 레이블 이웃 수) / k

  EMA Mode:
  c_i = (cosine_similarity(현재예측, EMA예측) + 1) / 2

  Confidence Gating:
  V'_i = c_i · V_i  (with c_i.detach())

  ---
  💡 지도교수님께 강조할 포인트

  1. Module 2 - 주파수 적응성:
    - "Heterophilic 그래프는 mid-band, Homophilic 그래프는 low-band 자동 선호"
    - Chameleon에서 α_mid=0.14로 진화 (초기 0.12)
  2. Module 3 - Stop-Gradient 중요성:
    - "Confidence를 학습하면 feedback loop → 불안정"
    - Data-dependent gating hyperparameter로 취급
  3. 실험 결과:
    - Heterophilic 그래프 +5-6% 향상
    - 표준편차 3.4배 감소 (안정성 증가)
  4. Module 4-5 제외 사유:
    - LoRA와 Spectral Loss는 implementation detail
    - Module 2-3가 핵심 contribution (주파수 적응 + 신뢰도 기반 게이팅)
