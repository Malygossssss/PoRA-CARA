# 线索冲突 Stage 搜索使用指南

在同一个冻结的 C0 上，比较四阶段结构的线索冲突 AUC、随机像素对 AUC 和冻结 Δm。每个 stage 可选 `B`（task-prompt + group-LoRA）、`P`（task-prompt）或 `G`（group-LoRA），例如 `PBBB` 表示第一个 stage 只用 task-prompt。三种方法各选一个胜者，再用正式训练检验选择效果。实验定义见[实施计划](docs/plans/2026-12-01-cue-conflict-stage-search.md)。

## 运行前准备

在项目根目录使用已有 PyTorch 环境执行下列命令。本地 PowerShell 可用 `./.venv/Scripts/python.exe` 替换 `python`。

| 输入 | 默认位置与要求 |
| --- | --- |
| 搜索设置 | [configs/cue_conflict/swin_t_pascal.yaml](configs/cue_conflict/swin_t_pascal.yaml)。`baseline` 和 `source_split` 的相对路径从仓库根目录解析。 |
| PASCAL-MT | [resolved_baseline.yaml](configs/stage_ablation/swin_t/resolved_baseline.yaml) 的 `DATA.DATA_PATH`，默认为 `PASCAL_MT`。需要 `ImageSets/Context/train.txt` 和 `val.txt`、`ImageSets/Parts/` 目录、图像及四任务完整标注。法线使用 `normals_distill/` 和 `pascal-context/trainval/`，显著性使用 `sal_distill/`。 |
| C0 和旧 split | `MODEL.INIT_CHECKPOINT` 指向 `post_affinity_checkpoint.pth`，其 SHA256 必须与 `MODEL.INIT_CHECKPOINT_SHA256` 一致。评分 YAML 的 `source_split` 指向同次 Stage-1 的 `meta_split.json`。两个 meta split 必须完整覆盖官方 train，彼此及与官方 val 均无交集。 |

评分设备默认是 `cuda`，前向批大小为 4。完整数据可用、仅有 CPU 时，在评分 YAML 中将 `scoring.device` 改为 `cpu`，并用新的输出目录重新预检。预检和评分使用同一数值环境。正式训练需要支持 CUDA/NCCL 的单卡环境。

## 1. 预检并锁定像素对

```powershell
python scripts/search_cue_conflict.py preflight --cfg configs/cue_conflict/swin_t_pascal.yaml --output output/cue_conflict/protocol
```

预检先验证输入文件和 C0，再使用官方 train 下的 meta-train 拟合 RGB 对比度分箱，使用 meta-val 锁定评分像素对。官方 val 留给正式训练评估。

- `coverage.json` 列出两个 meta split 各自的 16 个格子。先看 `status`，再看各格的 `deficits`、`independent_images` 和 `interior_texture_fraction`，以及各 split 的 `rgb_contrast_auc`。
- `status: ready` 时，目录还会生成 `protocol.json` 和 `pair_plan.json`，分别锁定输入身份和两臂的像素对。每格默认 128 条比较，至少来自 16 张图像，每张图每格最多 8 条。纹理格至少一半干扰对位于稳定区域内部。
- `status: coverage_only` 时，先看配额缺口和 RGB 对比度 AUC。默认要求两种采样在两个 split 上的整体 RGB AUC 的 95% 图像重采样区间都包含 0.5。需要调整时，在 meta-train 上修订匹配设置，再用新目录预检。若终端提示缺少 `train.txt` 或 `val.txt`，先补齐 `PASCAL_MT` 官方清单，或把 baseline 的数据路径指向完整副本。

## 2. 先跑 9 个候选，再跑全量 81 个

```powershell
python scripts/search_cue_conflict.py score --protocol output/cue_conflict/protocol --candidates single-stage --output output/cue_conflict/pilot
python scripts/search_cue_conflict.py score --protocol output/cue_conflict/protocol --candidates all --output output/cue_conflict/full
```

`--protocol` 接收预检输出目录。试跑覆盖 `BBBB` 和八个单 stage 替换。先检查 `pilot/stage_roundtrip.json` 中 `BBBB → PBBB → GBBB → BBBB` 的特征与 logits 差异，以及 `repeated_bbbb_identical`。全量使用同一套锁定的图像和像素对，写入单独的 `full` 目录。

| 评分产物 | 看什么 |
| --- | --- |
| `scores/<modes>.json` | 每个候选的三种评分、各任务和格子的统计、冻结 Δm 原始指标及一次共享前向的成本。 |
| `rankings.csv` | 三种方法各自的排名、得分、并列结构和分项。精确同分按 `B`、`P`、`G` 的候选枚举顺序选择。 |
| `winners.json` | 三种方法的胜者、并列名单、读数完全相同的组合和共享前向总成本。 |

评分中断后重跑原命令，沿用同一个 `--output`，即可跳过通过完整性校验的候选。更改数据、配置、数值环境或评分代码后，重新预检并使用新目录。

## 3. 导出并运行正式训练

```powershell
python scripts/search_cue_conflict.py export --run output/cue_conflict/full --output output/cue_conflict/formal
```

导出需要完整的 81 个候选。`formal_runs.json` 的 `runs` 列出实际要运行的 YAML。`BBBB` 和三种方法的胜者按结构和 seed 去重，每个唯一结构使用 seed 0、1、2 从 C0 训练 300 epoch，共 3 至 12 次。下面的命令运行 BBBB 的 seed 0。

```bash
torchrun --standalone --nproc_per_node=1 main.py --cfg output/cue_conflict/formal/BBBB_seed0.yaml --disable_wandb
```

依次将 `--cfg` 换成清单中每个 `runs[].config`，每条运行一次。保持导出的配置和输出位置，以便汇总在 `formal/training/` 下找到每次运行的 `formal_endpoint_299.json` 和对应 checkpoint。

## 4. 汇总并读结果

```powershell
python scripts/search_cue_conflict.py summarize --formal-dir output/cue_conflict/formal
```

`formal/summary.json` 包含官方 val 在 epoch 299 的四任务原始指标和 Δm。mIoU 原值是 0 至 1 的比例，法线 mean 单位是度。`paired_winner_comparisons` 给出线索冲突胜者相对两个对照胜者的同 seed Δm 差值及均值，差值单位为百分点，正值表示线索冲突胜者更好。两种方法选中同一结构时，`same_structure` 为 `true`，它们共用训练结果。

## 本地验证

```powershell
python -m unittest discover -s tests -p "test_cue_conflict_*.py" -v
python -m unittest discover -s tests -p "test_kernel_stage_*.py" -v
python -m unittest discover -s tests -p "test_mtlora_prompt.py" -v
```
