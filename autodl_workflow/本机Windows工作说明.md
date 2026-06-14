# Windows local workflow

The local machine is used for code editing, small tests, thesis writing, and result analysis.

## Local responsibilities

- Edit `实验代码/`.
- Keep thesis files under `大论文/`.
- Keep literature PDFs and notes local.
- Run small smoke tests with CPU or a small GPU setting.
- Analyze downloaded AutoDL results.

## Suggested local smoke test

From the project root in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File autodl_workflow/scripts/windows_smoke_dataset10.ps1
```

The smoke test writes to:

```text
实验结果/WindowsSmoke/
```

## What Codex should modify locally

- Python model code
- training/evaluation scripts
- plotting scripts
- thesis tables and figures
- paper/PPT documents

## What AutoDL should do

- Long training
- GPU-heavy ablations
- Dataset30 experiments
- final checkpoint generation


