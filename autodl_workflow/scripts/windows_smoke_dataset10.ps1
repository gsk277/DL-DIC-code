$ErrorActionPreference = "Stop"

$out = "实验结果\WindowsSmoke\Dataset10_medium_smoke"
New-Item -ItemType Directory -Force -Path $out | Out-Null

python "实验代码\baselines\train_unet_baseline.py" `
  --train-dir "实验数据\R3格式\Dataset10_medium\Train" `
  --train-annotations "实验数据\R3格式\Dataset10_medium\Train_Annotations.csv" `
  --test-dir "实验数据\R3格式\Dataset10_medium\Test" `
  --test-annotations "实验数据\R3格式\Dataset10_medium\Test_Annotations.csv" `
  --out $out `
  --epochs 1 `
  --batch-size 1 `
  --lr 1e-4 `
  --device cpu `
  --model coarse_to_fine_refined_correlation_unet `
  --corr-radius 3 `
  --coarse-scale 4 `
  --sequence-loss

python --version | Out-File -FilePath (Join-Path $out "run_info.txt") -Encoding utf8
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())" | Out-File -FilePath (Join-Path $out "run_info.txt") -Append -Encoding utf8
