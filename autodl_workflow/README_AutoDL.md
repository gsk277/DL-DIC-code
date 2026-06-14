# AutoDL workflow for this DIC thesis project

This folder is the operating guide for the split workflow:

- Windows local machine: edit code, manage thesis files, run small smoke tests.
- AutoDL GPU server: run training, save logs/checkpoints/results, send results back.

## 1. What should be synchronized to AutoDL

Synchronize only the experiment-related folders and lightweight metadata:

```text
实验代码/
实验数据/R3格式/Dataset10_medium/
实验数据/R3格式/Dataset30_medium/
实验数据/R3格式/Generalization_*/
实验数据/公开数据集/
实验结果/AutoDL/              # created on AutoDL
autodl_workflow/
```

Do not synchronize thesis Word files, PPT files, literature PDFs, render folders, or Codex cache folders. They are local-document assets, not training assets.

## 2. Recommended AutoDL project layout

After upload, keep the project root like this:

```text
project/
  实验代码/
  实验数据/
  实验结果/
  autodl_workflow/
```

Run all shell scripts from the project root:

```bash
bash autodl_workflow/scripts/autodl_train_ctf_dataset10.sh
```

## 3. First-time environment setup on AutoDL

```bash
conda create -n dic python=3.8 -y
conda activate dic
pip install -r autodl_workflow/requirements_autodl.txt
```

Record the environment for the thesis appendix:

```bash
python --version
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
nvidia-smi
```

## 4. Daily loop

1. Edit code locally with Codex on Windows.
2. Run a small smoke test locally if needed.
3. Synchronize `实验代码/`, selected `实验数据/`, and `autodl_workflow/` to AutoDL.
4. On AutoDL, start `tmux`:

```bash
tmux new -s dic
```

5. Run one training command.
6. Download `实验结果/AutoDL/` back to Windows.
7. Let Codex analyze `training_log.csv`, `summary_metrics.csv`, `best_metrics.csv`, figures, and logs.

## 5. Main training commands

CTF-MCRR-Net:

```bash
bash autodl_workflow/scripts/autodl_train_ctf_dataset10.sh
bash autodl_workflow/scripts/autodl_train_ctf_dataset30.sh
```

SC-CTF-MCRR-Net:

```bash
bash autodl_workflow/scripts/autodl_train_sc_dataset10.sh
bash autodl_workflow/scripts/autodl_train_sc_dataset30.sh
```

Small smoke test:

```bash
bash autodl_workflow/scripts/autodl_smoke_dataset10.sh
```

## 6. Result folder convention

All AutoDL outputs should be placed under:

```text
实验结果/AutoDL/
```

Each run folder should contain:

```text
training_log.csv
summary_metrics.csv
best_metrics.csv
*.pth
run_info.txt
```

This keeps cloud-generated results separate from older local experiments.


