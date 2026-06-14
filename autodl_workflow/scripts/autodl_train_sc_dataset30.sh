#!/usr/bin/env bash
set -euo pipefail

OUT="实验结果/AutoDL/SC_CTF_MCRR_Net/Dataset30_medium_lambda_${STRAIN_LOSS_WEIGHT:-0.5}"
mkdir -p "$OUT"

python "实验代码/baselines/train_unet_baseline.py" \
  --train-dir "实验数据/R3格式/Dataset30_medium/Train" \
  --train-annotations "实验数据/R3格式/Dataset30_medium/Train_Annotations.csv" \
  --test-dir "实验数据/R3格式/Dataset30_medium/Test" \
  --test-annotations "实验数据/R3格式/Dataset30_medium/Test_Annotations.csv" \
  --out "$OUT" \
  --epochs "${EPOCHS:-30}" \
  --batch-size "${BATCH_SIZE:-4}" \
  --lr "${LR:-1e-4}" \
  --device cuda \
  --model coarse_to_fine_refined_correlation_unet \
  --corr-radius "${CORR_RADIUS:-3}" \
  --coarse-scale "${COARSE_SCALE:-4}" \
  --strain-loss-weight "${STRAIN_LOSS_WEIGHT:-0.5}" \
  --sequence-loss

{
  date
  echo "EPOCHS=${EPOCHS:-30}; BATCH_SIZE=${BATCH_SIZE:-4}; LR=${LR:-1e-4}; CORR_RADIUS=${CORR_RADIUS:-3}; COARSE_SCALE=${COARSE_SCALE:-4}; STRAIN_LOSS_WEIGHT=${STRAIN_LOSS_WEIGHT:-0.5}"
  python --version
  python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())"
  nvidia-smi || true
} > "$OUT/run_info.txt"

