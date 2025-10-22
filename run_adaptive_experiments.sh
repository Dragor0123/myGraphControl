#!/bin/bash

# ============================================================================
# Spec-Control Adaptive Experiments - Homophily-Aware Configuration
# ============================================================================
# Based on findings: Spectral loss harmful for homophilic graphs
# ============================================================================

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_DIR="logs/adaptive_experiments_${TIMESTAMP}"
mkdir -p ${LOG_DIR}

echo "================================================================"
echo "Starting Adaptive Experiments - Homophily-Aware Spec-Control"
echo "================================================================"
echo "Key Fix: Disable/reduce spectral loss for homophilic graphs"
echo "  - Heterophilic (h<0.5): Full Spec-Control"
echo "  - Homophilic (h≥0.5): spec_w=0.0, reduced LoRA"
echo "================================================================"
echo ""

START_TIME=$(date +%s)

# ============================================================================
# HETEROPHILIC GRAPHS: Full Spec-Control (λ_spec=1e-3)
# ============================================================================

echo "[GPU 0] Chameleon (h=0.235) - Full Spec-Control..."
CUDA_VISIBLE_DEVICES=0 python graphcontrol.py \
  --dataset Chameleon \
  --seeds 0 1 2 3 4 \
  --continuous \
  --band_gate --cheb_k 3 \
  --confidence ema --conf_tau 0.9 --conf_warmup 10 \
  --lora --lora_rank 4 --lora_alpha 1.0 --lora_dropout 0.05 \
  --phase1_epochs 80 --phase2_epochs 60 \
  --cons_w 0.1 --spec_w 1e-3 --lora_w 1e-4 \
  --epochs 150 \
  > ${LOG_DIR}/chameleon_full.log 2>&1 &
PID_CHAMELEON=$!
echo "  PID: ${PID_CHAMELEON}"

echo "[GPU 1] Squirrel (h=0.224) - Full Spec-Control..."
CUDA_VISIBLE_DEVICES=1 python graphcontrol.py \
  --dataset Squirrel \
  --seeds 0 1 2 3 4 \
  --continuous \
  --band_gate --cheb_k 3 \
  --confidence ema --conf_tau 0.9 --conf_warmup 10 \
  --lora --lora_rank 4 --lora_alpha 1.0 --lora_dropout 0.05 \
  --phase1_epochs 80 --phase2_epochs 60 \
  --cons_w 0.1 --spec_w 1e-3 --lora_w 1e-4 \
  --epochs 150 \
  > ${LOG_DIR}/squirrel_full.log 2>&1 &
PID_SQUIRREL=$!
echo "  PID: ${PID_SQUIRREL}"

# ============================================================================
# HOMOPHILIC GRAPHS: No Spectral Loss (λ_spec=0.0)
# ============================================================================

echo "[GPU 2] Photo (h=0.827) - Adaptive (NO spectral loss)..."
CUDA_VISIBLE_DEVICES=2 python graphcontrol.py \
  --dataset Photo \
  --seeds 0 1 2 3 4 \
  --continuous \
  --band_gate --cheb_k 3 \
  --confidence ema --conf_tau 0.9 --conf_warmup 10 \
  --lora --lora_rank 2 \
  --phase1_epochs 80 --phase2_epochs 60 \
  --cons_w 0.2 --spec_w 0.0 --lora_w 1e-4 \
  --epochs 150 \
  > ${LOG_DIR}/photo_adaptive.log 2>&1 &
PID_PHOTO=$!
echo "  PID: ${PID_PHOTO} (spec_w=0.0, cons_w=0.2, lora_rank=2)"

echo "[GPU 3] Cora_ML (h=0.789) - Adaptive (NO spectral loss)..."
CUDA_VISIBLE_DEVICES=3 python graphcontrol.py \
  --dataset Cora_ML \
  --seeds 0 1 2 3 4 \
  --continuous \
  --band_gate --cheb_k 3 \
  --confidence ema --conf_tau 0.9 --conf_warmup 10 \
  --lora --lora_rank 2 \
  --phase1_epochs 80 --phase2_epochs 60 \
  --cons_w 0.2 --spec_w 0.0 --lora_w 1e-4 \
  --epochs 150 \
  > ${LOG_DIR}/cora_ml_adaptive.log 2>&1 &
PID_CORA=$!
echo "  PID: ${PID_CORA} (spec_w=0.0, cons_w=0.2, lora_rank=2)"

echo "[GPU 4] DBLP (h=0.828) - Adaptive (NO spectral loss)..."
CUDA_VISIBLE_DEVICES=4 python graphcontrol.py \
  --dataset DBLP \
  --seeds 0 1 2 3 4 \
  --continuous \
  --band_gate --cheb_k 3 \
  --confidence ema --conf_tau 0.9 --conf_warmup 10 \
  --lora --lora_rank 2 \
  --phase1_epochs 80 --phase2_epochs 60 \
  --cons_w 0.2 --spec_w 0.0 --lora_w 1e-4 \
  --epochs 150 \
  > ${LOG_DIR}/dblp_adaptive.log 2>&1 &
PID_DBLP=$!
echo "  PID: ${PID_DBLP} (spec_w=0.0, cons_w=0.2, lora_rank=2)"

# ============================================================================
# EDGE CASE: Actor (heterophilic but problematic)
# ============================================================================

echo "[GPU 5] Actor (h=0.219) - Module 1 only (safest)..."
CUDA_VISIBLE_DEVICES=5 python graphcontrol.py \
  --dataset Actor \
  --seeds 0 1 2 3 4 \
  --continuous \
  --epochs 150 \
  > ${LOG_DIR}/actor_module1_only.log 2>&1 &
PID_ACTOR=$!
echo "  PID: ${PID_ACTOR} (Module 1 only - baseline)"

echo ""
echo "================================================================"
echo "All experiments started!"
echo "================================================================"
echo "Configuration summary:"
echo ""
echo "HETEROPHILIC (h<0.5) - Full Spec-Control:"
echo "  - Chameleon: spec_w=1e-3, lora_rank=4"
echo "  - Squirrel:  spec_w=1e-3, lora_rank=4"
echo ""
echo "HOMOPHILIC (h≥0.5) - Adaptive (NO spectral loss):"
echo "  - Photo:    spec_w=0.0, lora_rank=2, cons_w=0.2"
echo "  - Cora_ML:  spec_w=0.0, lora_rank=2, cons_w=0.2"
echo "  - DBLP:     spec_w=0.0, lora_rank=2, cons_w=0.2"
echo ""
echo "EDGE CASE:"
echo "  - Actor:    Module 1 only (continuous soft-kernel)"
echo "================================================================"
echo ""

# Wait for all jobs
wait

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
HOURS=$((ELAPSED / 3600))
MINUTES=$(((ELAPSED % 3600) / 60))

echo ""
echo "================================================================"
echo "All experiments completed!"
echo "================================================================"
echo "Total time: ${HOURS}h ${MINUTES}m"
echo ""

# Extract results
echo "ADAPTIVE RESULTS:"
echo "================================================================"
for dataset in chameleon_full squirrel_full photo_adaptive cora_ml_adaptive dblp_adaptive actor_module1_only; do
    if [ -f "${LOG_DIR}/${dataset}.log" ]; then
        result=$(grep 'final_acc' ${LOG_DIR}/${dataset}.log | tail -1)
        if [ -n "$result" ]; then
            echo "${dataset}: ${result}"
        else
            echo "${dataset}: [ERROR] No result found"
        fi
    fi
done
echo "================================================================"

# Create summary
SUMMARY_FILE="${LOG_DIR}/ADAPTIVE_SUMMARY.txt"
echo "Spec-Control Adaptive Experiments - Summary" > ${SUMMARY_FILE}
echo "===========================================" >> ${SUMMARY_FILE}
echo "Timestamp: ${TIMESTAMP}" >> ${SUMMARY_FILE}
echo "Total time: ${HOURS}h ${MINUTES}m" >> ${SUMMARY_FILE}
echo "" >> ${SUMMARY_FILE}
echo "Key Fix: Spectral loss disabled for homophilic graphs" >> ${SUMMARY_FILE}
echo "" >> ${SUMMARY_FILE}
echo "Configuration:" >> ${SUMMARY_FILE}
echo "  HETEROPHILIC (h<0.5): spec_w=1e-3, lora_rank=4" >> ${SUMMARY_FILE}
echo "  HOMOPHILIC (h≥0.5):   spec_w=0.0, lora_rank=2, cons_w=0.2" >> ${SUMMARY_FILE}
echo "" >> ${SUMMARY_FILE}
echo "Results:" >> ${SUMMARY_FILE}
echo "===========================================" >> ${SUMMARY_FILE}

for dataset in chameleon_full squirrel_full photo_adaptive cora_ml_adaptive dblp_adaptive actor_module1_only; do
    if [ -f "${LOG_DIR}/${dataset}.log" ]; then
        result=$(grep 'final_acc' ${LOG_DIR}/${dataset}.log | tail -1)
        if [ -n "$result" ]; then
            echo "${dataset}: ${result}" >> ${SUMMARY_FILE}
        fi
    fi
done

echo "" >> ${SUMMARY_FILE}
echo "Comparison with previous run:" >> ${SUMMARY_FILE}
echo "===========================================" >> ${SUMMARY_FILE}
echo "Previous (uniform config):" >> ${SUMMARY_FILE}
echo "  Chameleon: 0.4636±0.0087" >> ${SUMMARY_FILE}
echo "  Squirrel:  0.3274±0.0092" >> ${SUMMARY_FILE}
echo "  Photo:     0.8327±0.0109 ← DEGRADED!" >> ${SUMMARY_FILE}
echo "  Cora_ML:   0.6286±0.0197 ← CRITICAL FAILURE!" >> ${SUMMARY_FILE}
echo "  DBLP:      0.8113±0.0016" >> ${SUMMARY_FILE}
echo "  Actor:     0.2546±0.0057" >> ${SUMMARY_FILE}
echo "" >> ${SUMMARY_FILE}
echo "Expected (adaptive config):" >> ${SUMMARY_FILE}
echo "  Chameleon: ~0.46 (no change - already good)" >> ${SUMMARY_FILE}
echo "  Squirrel:  ~0.33 (no change - already good)" >> ${SUMMARY_FILE}
echo "  Photo:     ~0.91 (RECOVERY from 0.83)" >> ${SUMMARY_FILE}
echo "  Cora_ML:   ~0.80 (RECOVERY from 0.63)" >> ${SUMMARY_FILE}
echo "  DBLP:      ~0.81 (stable)" >> ${SUMMARY_FILE}
echo "  Actor:     ~0.26 (Module 1 baseline)" >> ${SUMMARY_FILE}

echo "Summary saved to: ${SUMMARY_FILE}"
echo "Done!"
