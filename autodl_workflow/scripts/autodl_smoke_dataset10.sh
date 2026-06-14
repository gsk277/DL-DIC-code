#!/usr/bin/env bash
set -euo pipefail

mkdir -p "实验结果/AutoDL/smoke_dataset10"

python "实验代码/baselines/train_unet_baseline.py" \
  --train-dir "实验数据/R3格式/Dataset10_medium/Train" \
  --train-annotations "实验数据/R3格式/Dataset10_medium/Train_Annotations.csv" \
  --test-dir "实验数据/R3格式/Dataset10_medium/Test" \
  --test-annotations "实验数据/R3格式/Dataset10_medium/Test_Annotations.csv" \
  --out "实验结果/AutoDL/smoke_dataset10" \
  --epochs 1 \
  --batch-size 2 \
  --lr 1e-4 \
  --device cuda \
  --model coarse_to_fine_refined_correlation_unet \
  --corr-radius 3 \
  --coarse-scale 4 \
  --sequence-loss

{
  date
  python --version
  python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())"
  nvidia-smi || true
} > "实验结果/AutoDL/smoke_dataset10/run_info.txt"

