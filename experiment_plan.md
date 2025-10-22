● Issue 1-3 해결이 완료되었으니, 이제 체계적인 실험 계획을 제안하겠습니다. CLAUDE.md Section 7의 가이드라인을 기반으로 단계별로 진행하는 것이 좋겠습니다.

  제안 실험 로드맵 (총 ~16시간, 6× RTX 4090)

  Phase 1: Smoke Test (1-2시간) - 파이프라인 검증

  전체 Spec-Control 스택이 정상 작동하는지 빠르게 확인합니다.

  # Test 1: Heterophilic (Chameleon) - Full Spec-Control
  python graphcontrol.py --dataset Chameleon --seeds 0 --continuous --band_gate --cheb_k 3 --confidence ema --conf_tau 0.9 --conf_warmup 10 --lora --lora_rank 4 --phase1_epochs 20 --phase2_epochs 20 --cons_w 0.1 --spec_w 1e-3 --lora_w 1e-4 --epochs 50

  # Test 2: Homophilic (Photo) - 빠른 수렴 확인
  python graphcontrol.py --dataset Photo --seeds 0 --continuous --band_gate --confidence ema --lora --phase1_epochs 20 --phase2_epochs 20 --epochs 50

  기대 결과:
  - Chameleon: 0.40~0.45 (baseline ~0.41)
  - Photo: 0.90+ (baseline ~0.90)
  - 로그에서 확인: alphas 진화, RMS_H/L < 5.0, LoRA reg 정상 작동

  ---
  Phase 2: Ablation Studies (3-4시간) - 각 모듈 기여도 검증

  각 모듈을 제거했을 때의 성능 저하를 측정합니다.

  # Dataset: Chameleon (heterophilic) + Squirrel
  # Seeds: 0,1,2 (빠른 통계 확보)

  # Baseline 1: Binary threshold (Module 1 제외)
  python graphcontrol.py --dataset Chameleon --seeds 0 1 2 \
    --threshold 0.17 --epochs 100

  # Baseline 2: Continuous only (Module 2-5 제외)
  python graphcontrol.py --dataset Chameleon --seeds 0 1 2 \
    --continuous --epochs 100

  # Ablation A: No Band-Gating (Module 2 제외)
  python graphcontrol.py --dataset Chameleon --seeds 0 1 2 \
    --continuous --epochs 100

  # Ablation B: No Confidence (Module 3 제외)
  python graphcontrol.py --dataset Chameleon --seeds 0 1 2 \
    --continuous --band_gate --epochs 100

  # Ablation C: No LoRA (Module 4 제외)
  python graphcontrol.py --dataset Chameleon --seeds 0 1 2 \
    --continuous --band_gate --confidence ema --epochs 100

  # Ablation D: No Spectral Loss (Module 5 일부 제외)
  python graphcontrol.py --dataset Chameleon --seeds 0 1 2 \
    --continuous --band_gate --confidence ema --lora \
    --phase1_epochs 50 --phase2_epochs 50 \
    --cons_w 0.1 --spec_w 0.0 --lora_w 1e-4 --epochs 100

  # Full Spec-Control
  python graphcontrol.py --dataset Chameleon --seeds 0 1 2 \
    --continuous --band_gate --confidence ema --lora \
    --phase1_epochs 50 --phase2_epochs 50 \
    --cons_w 0.1 --spec_w 1e-3 --lora_w 1e-4 --epochs 100

  분석 항목:
  - Win rate: Full vs 각 Ablation (승률 >60%면 해당 모듈 유효)
  - Accuracy 차이: Full - Ablation (통계적 유의성 t-test)

  ---
  Phase 3: Main Experiments (8-12시간, 병렬) - 6개 데이터셋 검증

  GPU 할당 (병렬 실행):
  # GPU 0: Chameleon (heterophilic)
  CUDA_VISIBLE_DEVICES=0 python graphcontrol.py --dataset Chameleon --seeds 0 1 2 3 4 \
    --continuous --band_gate --cheb_k 3 --confidence ema \
    --lora --lora_rank 4 --phase1_epochs 80 --phase2_epochs 60 \
    --cons_w 0.1 --spec_w 1e-3 --lora_w 1e-4 --epochs 150 &

  # GPU 1: Squirrel (heterophilic)
  CUDA_VISIBLE_DEVICES=1 python graphcontrol.py --dataset Squirrel --seeds 0 1 2 3 4 \
    --continuous --band_gate --confidence ema --lora \
    --phase1_epochs 80 --phase2_epochs 60 \
    --cons_w 0.1 --spec_w 1e-3 --lora_w 1e-4 --epochs 150 &

  # GPU 2: Photo (homophilic)
  CUDA_VISIBLE_DEVICES=2 python graphcontrol.py --dataset Photo --seeds 0 1 2 3 4 \
    --continuous --band_gate --confidence ema --lora \
    --phase1_epochs 80 --phase2_epochs 60 \
    --cons_w 0.1 --spec_w 1e-3 --lora_w 1e-4 --epochs 150 &

  # GPU 3: Cora_ML (homophilic)
  CUDA_VISIBLE_DEVICES=3 python graphcontrol.py --dataset Cora_ML --seeds 0 1 2 3 4 \
    --continuous --band_gate --confidence ema --lora \
    --phase1_epochs 80 --phase2_epochs 60 \
    --cons_w 0.1 --spec_w 1e-3 --lora_w 1e-4 --epochs 150 &

  # GPU 4: DBLP (homophilic)
  CUDA_VISIBLE_DEVICES=4 python graphcontrol.py --dataset DBLP --seeds 0 1 2 3 4 \
    --continuous --band_gate --confidence ema --lora \
    --phase1_epochs 80 --phase2_epochs 60 \
    --cons_w 0.1 --spec_w 1e-3 --lora_w 1e-4 --epochs 150 &

  # GPU 5: Actor 제외 (Phase 4에서 별도 처리)

  wait

  Success Criteria (CLAUDE.md Section 12):
  - ✅ Minimum: 6개 중 5개 데이터셋에서 binary baseline 초과 (p<0.05)
  - ✅ Target: Heterophilic 데이터셋 +5% 이상
  - ✅ Stretch: Heterophilic +10%

  ---
  Phase 4: Actor Edge Case (2-3시간) - Section 6 Playbook

  Actor는 exp1002.txt에서 -3.1% 저하를 보였으므로, CLAUDE.md Section 6의 remedy를 순차 적용합니다.

  # Remedy 1: RBF kernel + feature normalization
  CUDA_VISIBLE_DEVICES=5 python graphcontrol.py --dataset Actor --seeds 0 1 2 3 4 \
    --continuous --kernel rbf --feature_norm zscore \
    --band_gate --confidence ema --lora \
    --phase1_epochs 80 --phase2_epochs 60 \
    --cons_w 0.1 --spec_w 1e-3 --lora_w 1e-4 --epochs 150

  # Remedy 2 (if Remedy 1 fails): k ↑ + high-band cap
  CUDA_VISIBLE_DEVICES=5 python graphcontrol.py --dataset Actor --seeds 0 1 2 3 4 \
    --continuous --kernel rbf --feature_norm zscore --topk_offset 20 \
    --band_gate --alpha_high_max 0.5 --confidence ema --lora \
    --phase1_epochs 80 --phase2_epochs 60 \
    --cons_w 0.2 --spec_w 1e-3 --lora_w 1e-4 --epochs 150

  # Remedy 3 (if Remedy 2 fails): per-band normalization
  CUDA_VISIBLE_DEVICES=5 python graphcontrol.py --dataset Actor --seeds 0 1 2 3 4 \
    --continuous --kernel rbf --feature_norm zscore --topk_offset 20 \
    --band_gate --norm_per_band --alpha_high_max 0.5 --confidence ema --lora \
    --phase1_epochs 80 --phase2_epochs 60 \
    --cons_w 0.2 --spec_w 1e-3 --lora_w 1e-4 --epochs 150

  Recovery Goal:
  - Actor accuracy ≥ binary baseline (0.267)

  ---
  Phase 5: Analysis & Reporting (1시간)

  실험 완료 후 다음 지표를 집계합니다:

  1. Table 1: Main Results
  Dataset      Binary      Spec-Control    Δ        p-value
  Chameleon    0.412±0.032  ?±?            ?        ?
  Squirrel     0.266±0.013  ?±?            ?        ?
  Photo        0.895±0.006  ?±?            ?        ?
  Cora_ML      ?±?          ?±?            ?        ?
  DBLP         ?±?          ?±?            ?        ?
  Actor        0.267±0.007  ?±?            ?        ?
  2. Table 2: Ablation Win Rate
  각 ablation vs Full Spec-Control의 승률 계산
  3. Figure Analysis
    - Band gate evolution (α_L, α_M, α_H)
    - RMS ratio H/L 추이 (고주파 폭주 감지)
    - LoRA reg vs epoch

  ---
  추천 실행 순서

  지금 즉시 실행:
  # Step 1: Smoke Test (Chameleon만, 30분)
  python graphcontrol.py --dataset Chameleon --seeds 0 \
    --continuous --band_gate --confidence ema --lora \
    --phase1_epochs 20 --phase2_epochs 20 --epochs 50

  Smoke Test 성공 시:
  - Phase 2 (Ablation) 또는 Phase 3 (Main Experiments) 중 선택
  - 추천: Phase 3 먼저 실행 (6 GPU 병렬로 overnight run)
  - 다음날 Phase 2 (Ablation)으로 모듈별 기여도 분석

  우선순위가 높은 실험:
  1. Chameleon + Squirrel (heterophilic) - 가장 큰 gain 예상
  2. Photo (homophilic) - 안정성 검증
  3. Actor (edge case) - Playbook 효과 검증