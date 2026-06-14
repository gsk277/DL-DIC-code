# Sync manifest

## Upload to AutoDL

Required:

- `实验代码/`
- `autodl_workflow/`
- `实验数据/R3格式/Dataset10_medium/`
- `实验数据/R3格式/Dataset30_medium/`

Optional, only when running generalization/public-data validation:

- `实验数据/R3格式/Generalization_disp_large/`
- `实验数据/R3格式/Generalization_disp_small/`
- `实验数据/R3格式/Generalization_illum_weak/`
- `实验数据/R3格式/Generalization_noise_high/`
- `实验数据/R3格式/Generalization_noise_none/`
- `实验数据/R3格式/Generalization_radius_large/`
- `实验数据/R3格式/Generalization_radius_small/`
- `实验数据/公开数据集/`

## Do not upload by default

- `大论文/`
- `综述/`
- `结构健康检测/`
- all literature PDFs in the project root
- `_Codex过程归档_可删/`
- `outputs/`, `render_tmp/`, `render_tmp_word/`
- Word/PPT render preview folders

## Download from AutoDL

Download only:

- `实验结果/AutoDL/`

Keep large checkpoints only for the final or best runs. For thesis writing, CSV metrics and selected figures are usually enough.


