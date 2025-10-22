#!/bin/bash

# ============================================================================
# Spec-Control Main Experiments - 6 Datasets Parallel Run
# ============================================================================
# Usage: bash run_main_experiments.sh
# Expected time: 8-12 hours (parallel on 6 GPUs)
# ============================================================================

# Create log directory with timestamp
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_DIR="logs/main_experiments_${TIMESTAMP}"
mkdir -p ${LOG_DIR}

echo "================================================================"
echo "Starting Main Experiments - Full Spec-Control"
echo "================================================================"
echo "Timestamp: ${TIMESTAMP}"
echo "Log directory: ${LOG_DIR}"
echo "Datasets: Chameleon, Squirrel, Photo, Cora_ML, DBLP, Actor"
echo "Seeds: 0,1,2,3,4 (5 seeds per dataset)"
echo "Expected time: 8-12 hours"
echo "================================================================"
echo ""

# Start time
START_TIME=$(date +%s)

# GPU 0: Chameleon (Heterophilic - Most important!)
echo "[GPU 0] Starting Chameleon..."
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
  > ${LOG_DIR}/chameleon.log 2>&1 &
PID_CHAMELEON=$!
echo "  PID: ${PID_CHAMELEON}"

# GPU 1: Squirrel (Heterophilic)
echo "[GPU 1] Starting Squirrel..."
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
  > ${LOG_DIR}/squirrel.log 2>&1 &
PID_SQUIRREL=$!
echo "  PID: ${PID_SQUIRREL}"

# GPU 2: Photo (Homophilic)
echo "[GPU 2] Starting Photo..."
CUDA_VISIBLE_DEVICES=2 python graphcontrol.py \
  --dataset Photo \
  --seeds 0 1 2 3 4 \
  --continuous \
  --band_gate --cheb_k 3 \
  --confidence ema --conf_tau 0.9 --conf_warmup 10 \
  --lora --lora_rank 4 --lora_alpha 1.0 --lora_dropout 0.05 \
  --phase1_epochs 80 --phase2_epochs 60 \
  --cons_w 0.1 --spec_w 1e-3 --lora_w 1e-4 \
  --epochs 150 \
  > ${LOG_DIR}/photo.log 2>&1 &
PID_PHOTO=$!
echo "  PID: ${PID_PHOTO}"

# GPU 3: Cora_ML (Homophilic)
echo "[GPU 3] Starting Cora_ML..."
CUDA_VISIBLE_DEVICES=3 python graphcontrol.py \
  --dataset Cora_ML \
  --seeds 0 1 2 3 4 \
  --continuous \
  --band_gate --cheb_k 3 \
  --confidence ema --conf_tau 0.9 --conf_warmup 10 \
  --lora --lora_rank 4 --lora_alpha 1.0 --lora_dropout 0.05 \
  --phase1_epochs 80 --phase2_epochs 60 \
  --cons_w 0.1 --spec_w 1e-3 --lora_w 1e-4 \
  --epochs 150 \
  > ${LOG_DIR}/cora_ml.log 2>&1 &
PID_CORA=$!
echo "  PID: ${PID_CORA}"

# GPU 4: DBLP (Homophilic)
echo "[GPU 4] Starting DBLP..."
CUDA_VISIBLE_DEVICES=4 python graphcontrol.py \
  --dataset DBLP \
  --seeds 0 1 2 3 4 \
  --continuous \
  --band_gate --cheb_k 3 \
  --confidence ema --conf_tau 0.9 --conf_warmup 10 \
  --lora --lora_rank 4 --lora_alpha 1.0 --lora_dropout 0.05 \
  --phase1_epochs 80 --phase2_epochs 60 \
  --cons_w 0.1 --spec_w 1e-3 --lora_w 1e-4 \
  --epochs 150 \
  > ${LOG_DIR}/dblp.log 2>&1 &
PID_DBLP=$!
echo "  PID: ${PID_DBLP}"

# GPU 5: Actor (Edge case - may need remedies)
echo "[GPU 5] Starting Actor..."
CUDA_VISIBLE_DEVICES=5 python graphcontrol.py \
  --dataset Actor \
  --seeds 0 1 2 3 4 \
  --continuous \
  --band_gate --cheb_k 3 \
  --confidence ema --conf_tau 0.9 --conf_warmup 10 \
  --lora --lora_rank 4 --lora_alpha 1.0 --lora_dropout 0.05 \
  --phase1_epochs 80 --phase2_epochs 60 \
  --cons_w 0.1 --spec_w 1e-3 --lora_w 1e-4 \
  --epochs 150 \
  > ${LOG_DIR}/actor.log 2>&1 &
PID_ACTOR=$!
echo "  PID: ${PID_ACTOR}"

echo ""
echo "================================================================"
echo "All experiments started in background!"
echo "================================================================"
echo "Process IDs:"
echo "  Chameleon (GPU 0): ${PID_CHAMELEON}"
echo "  Squirrel  (GPU 1): ${PID_SQUIRREL}"
echo "  Photo     (GPU 2): ${PID_PHOTO}"
echo "  Cora_ML   (GPU 3): ${PID_CORA}"
echo "  DBLP      (GPU 4): ${PID_DBLP}"
echo "  Actor     (GPU 5): ${PID_ACTOR}"
echo ""
echo "Monitor progress with:"
echo "  tail -f ${LOG_DIR}/<dataset>.log"
echo "  watch -n 60 'nvidia-smi'"
echo ""
echo "Check final accuracies with:"
echo "  grep 'final_acc' ${LOG_DIR}/*.log"
echo ""
echo "Waiting for all experiments to complete..."
echo "================================================================"
echo ""

# Wait for all background jobs
wait

# End time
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

# Extract and display final accuracies
echo "FINAL RESULTS:"
echo "================================================================"
for dataset in chameleon squirrel photo cora_ml dblp actor; do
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
echo ""
echo "Full logs available in: ${LOG_DIR}/"
echo ""

# Create summary file
SUMMARY_FILE="${LOG_DIR}/SUMMARY.txt"
echo "Spec-Control Main Experiments - Summary" > ${SUMMARY_FILE}
echo "=========================================" >> ${SUMMARY_FILE}
echo "Timestamp: ${TIMESTAMP}" >> ${SUMMARY_FILE}
echo "Total time: ${HOURS}h ${MINUTES}m" >> ${SUMMARY_FILE}
echo "" >> ${SUMMARY_FILE}
echo "Configuration:" >> ${SUMMARY_FILE}
echo "  - Seeds: 0,1,2,3,4" >> ${SUMMARY_FILE}
echo "  - Epochs: Phase-1 (80) + Phase-2 (60) = 140" >> ${SUMMARY_FILE}
echo "  - Modules: Continuous + Band-Gating + Confidence-EMA + LoRA" >> ${SUMMARY_FILE}
echo "  - Loss weights: λ_cons=0.1, λ_spec=1e-3, λ_lora=1e-4" >> ${SUMMARY_FILE}
echo "" >> ${SUMMARY_FILE}
echo "Results:" >> ${SUMMARY_FILE}
echo "=========================================" >> ${SUMMARY_FILE}

for dataset in chameleon squirrel photo cora_ml dblp actor; do
    if [ -f "${LOG_DIR}/${dataset}.log" ]; then
        result=$(grep 'final_acc' ${LOG_DIR}/${dataset}.log | tail -1)
        if [ -n "$result" ]; then
            echo "${dataset}: ${result}" >> ${SUMMARY_FILE}
        else
            echo "${dataset}: [ERROR] No result found" >> ${SUMMARY_FILE}
        fi
    fi
done

echo "" >> ${SUMMARY_FILE}
echo "Log files:" >> ${SUMMARY_FILE}
echo "==========================================" >> ${SUMMARY_FILE}
ls -lh ${LOG_DIR}/*.log >> ${SUMMARY_FILE}

echo "Summary saved to: ${SUMMARY_FILE}"
echo "Done!"
