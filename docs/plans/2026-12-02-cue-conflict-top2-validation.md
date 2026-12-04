# 线索冲突 AUC 双候选筛选验证计划

> **2026-12-04 修订**　A 轮已完成并通过原门槛。后续执行使用[线索冲突 AUC 与离散贝叶斯搜索完整测试计划](2026-12-04-cue-conflict-bayesian-search-validation.md)。新版沿用双候选训练和内部选型，在每轮冻结评分前加入离散贝叶斯提议，并设置等预算随机提议对照。下文保留 12 月 2 日的设计与当时状态。

> **执行交接**　2026-12-02，分支 `feat/cue-conflict-stage-search`，起点 `d2f7b43`。已完成 seed 0 的九结构试跑与历史回算。下文 A、B 两轮均待执行。接手模型从任务 1 开始，先完成 A 的去留判断。具备 `@executing-plans` 的执行环境可按任务逐项验收。

**目标**　每种方法只有两个结构的训练名额。检验线索冲突 AUC 能否稳定保留好结构，并在用内部验证集选定一个结构后，提高官方验证集上的 Δm。

**实验设计**　A 用已有九个结构检查采样稳定性，新增训练次数为零。A 通过后，B 用一批未参与方法开发的多阶段结构检验实际选型收益。名次相关性作辅助描述，停止按九个历史名次调整评分公式。

**技术栈**　PASCAL-Context、Swin-T、PyTorch、NumPy、YAML、unittest。正式训练使用单卡 CUDA/NCCL 和 `torchrun`。

---

## 一、先读这张决策表

| 步骤 | 要回答的问题 | 预算与产出 |
|---|---|---|
| A1 固定对比度箱，重抽配对 | 新抽样能否满足配额和 RGB 预检？ | 5 个新配对 seed，逐个记录通过或失败 |
| A2 重排九个已知结构 | 前二中较好的结构离历史冠军多远？只在 G 里选时还有收益吗？ | 每个有效 seed 评分 9 个结构，三种评分共享前向。出继续或停止的结论 |
| B1 锁定新名单 | 只改变 G 的位置，三种方法会选出不同名单吗？ | 默认 6 个双 G 结构，评分一次，每种方法选 2 个 |
| B2 内部选一、官方评估 | 相同训练预算下，最后选中的结构能提升多少 Δm？ | 每份名单 2 个结构 × 3 个训练 seed。完整对照实验最多 21 次训练，跨名单复用 |

**已商定的原则**　固定评分公式与 28 箱，先查采样稳定性，再查新结构。保留两个名额，统一 epoch 299，在内部选型，按相同训练 seed 比较。

**本计划建议的默认值**　5 个新采样 seed、6 个双 G 结构、B 的 500/500 内部分划、三 seed 均值选型及下文继续门槛。它们是预算和决策建议。需要修改时，在对应轮首次查看新分数前写进实验清单，说明原因。门槛用于决定投入，统计结论另行报告。

## 二、已有证据与回算基准

读 [原方法定义](2026-12-01-cue-conflict-stage-search.md)、[现有命令](../../README_CUE_CONFLICT.md) 和 [28 箱配置](../../configs/cue_conflict/swin_t_pascal_fine_contrast.yaml)。模式串按 S1 到 S4 排列，B 同时使用 task-prompt 和 group-LoRA，P 只用 task-prompt，G 只用 group-LoRA。

原始记录位于 `output/cue_conflict/` 下的 `protocol_fine_contrast/` 与 `pilot_fine_contrast/`。以下历史最佳 Δm 由研究者提供，每个结构取各自的最佳轮。A 的回算固定使用这张表，单位为 %。

| 结构 | 模式 | 历史最佳 Δm |
|---|---|---:|
| S1-G | GBBB | 5.488 |
| S2-G | BGBB | 5.421 |
| S3-G | BBGB | 5.378 |
| baseline | BBBB | 5.311 |
| S2-P | BPBB | 5.193 |
| S1-P | PBBB | 5.139 |
| S4-G | BBBG | 5.133 |
| S4-P | BBBP | 5.114 |
| S3-P | BBPB | 2.572 |

seed 0 用 621 张图，每种采样 2,048 条比较。S1-G 与 S4-G 均赢 1,253 条，AUC 均为 0.61181640625。按原枚举顺序单选 S4-G。三种评分均把 S3-P 排在末位。线索冲突 AUC 与历史最佳 Δm 的 Spearman ρ 为 0.437，移除 S3-P 后为 0.193。

| seed 0 的两个名额 | 候选 | 名单内最高历史 Δm（%） | 距历史冠军（百分点） |
|---|---|---:|---:|
| 线索冲突 AUC | BBBG、GBBB | 5.488 | 0 |
| 随机像素对 AUC | BBBB、BPBB | 5.311 | 0.177 |
| 冻结 Δm | BBBG、PBBB | 5.139 | 0.349 |
| 九个结构等概率抽两个 | 枚举 36 对取均值 | 5.340083 | 0.147917 |
| 四个单阶段 G 等概率抽两个 | 枚举 6 对取均值 | 5.447333 | 0.040667 |

双名额和 G 子集都是看过试跑后提出的。表中假定能挑中名单内历史成绩更好的那个，衡量的是名单保留的性能上限。B 用内部选型后实际取得的成绩。新找到的同协议 epoch 299 结果可单列回算，标注覆盖范围。

## 三、A 轮　固定评分，检验配对抽样的稳定性

### 任务 1　核对输入并复现历史回算

1. 核对 `configs/stage_ablation/swin_t/resolved_baseline.yaml` 中的 C0、任务分组、数据路径和 `source_split` 所在的评分 YAML。原 C0 SHA256 为 `b05959165782d239377e0ab144ff52f6426c3f0327c4851235ba75ff67e20281`。原协议 ID 为 `50064cfef52e0dc81c08b3e18d9d93d72daa9c793d5c44ff1e28da415eba1275`。
2. 原协议记录的是 Linux 绝对路径和 V100 数值环境。本机完整清单位于 `D:/04_Data/Dataset/PASCAL_MT/ImageSets/Context/`。跨机器时在新配置中解析实际数据路径，检查文件、split、分组、C0 与箱边界，重新生成本机协议。原试跑目录保留作只读参照。
3. 新建分析脚本 `scripts/analyze_cue_conflict_top2.py` 和测试 `tests/test_cue_conflict_top2.py`。先用旧 `rankings.csv`、`winners.json` 和历史表验算上表。精确同分沿用 `cue_conflict/runner.py::_rank` 的候选顺序，取排好序的前两行。第 2、3 名同分时记录完整并列名单和最终截取的两个。使用未舍入的分数。
4. 将实验清单、历史表和结果放在新根目录 `output/cue_conflict/top2_v1/`。清单记录数据与实现哈希、数值环境、seed、候选顺序、门槛、耗时和运行命令。代码或环境更换后重新预检，新旧运行分别标识。

**验收**　九个模式一一对应，三份名单与上表相符。枚举随机名单时无放回、无重复，命中冠军的比例分别为 8/36 和 3/6。构造三方并列的单测，仍只返回两个模式。

### 任务 2　把配对 seed 与分箱、重采样分开

当前 `cue_conflict/pairs.py` 中 `fit_contrast_bins` 与 `build_matched_plan` 都读 `matching.seed`，`cue_conflict/runner.py` 也把它用于图像 bootstrap。直接改 YAML 的 seed 会同时改变多个因素。

1. 在 `scripts/search_cue_conflict.py` 的 `preflight` 增加可选 `--pair-seed` 和 `--reference`。在 `cue_conflict/protocol.py`、`cue_conflict/runner.py` 接入校验和协议记录。缺省时走原入口。新入口读取已校验的旧协议与覆盖报告，固定 `semantic.contrast_bins` 中每个间距的边界及纹理阈值。保留 seed 0 的 meta-train 预检，核对其输入身份和覆盖报告哈希。
2. 只给 meta-val 的 `build_matched_plan` 传入 `{**matching, "seed": pair_seed}`。从相同的 1,000 张图池中抽样，记录实际入选图像数和 ID。图像集合可随配对变化，因此本轮反映整个抽样流程的波动。每个 seed 内的九个结构、两种 AUC 和冻结 Δm 共用同一图像集合。
3. 固定四任务及 16 格等权、每格 128 条、原角度与间距、四层特征距离、bootstrap seed 0、1,000 次图像重采样及 95% 区间。固定模型初始化随机状态，核对各运行加载后的 `c0_state_digest` 一致。新协议记录参考协议 ID、箱边界哈希、配对 seed、bootstrap seed 与配对清单哈希。继续验证候选缓存、C0 状态和切回 BBBB 的逐值复现。
4. 先用配对 seed 0 回归，再依次运行 1、2、3、4、5。核对 seed 0 的配对清单哈希和未舍入评分，若环境差异影响结果，记录差异并建立同环境的 seed 0 对照。两种采样的整体 RGB AUC 区间均须包含 0.5，且各格满足原配额。保留 `coverage_only` 的失败原因，计入预检通过率。技术中断可用相同 seed 恢复。

**验收**　同 seed 可复现，换 seed 后箱边界和 meta-train 报告一致、配对清单发生变化。预检失败的 seed 留在报告中，避免靠补抽挑选通过的样本。5 次评分依试跑耗时粗估约 3 小时 6 分，另计预检、seed 0 回归和环境差异。

**以下是任务 2 实现后的命令约定。** 当前分支已有 `score`，两个新预检参数待实现。以 seed 1 为例，在仓库根目录运行。预检返回 `ready` 后再评分。

```shell
python scripts/search_cue_conflict.py preflight --cfg configs/cue_conflict/swin_t_pascal_fine_contrast.yaml --reference output/cue_conflict/protocol_fine_contrast --pair-seed 1 --output output/cue_conflict/top2_v1/A/seed1/protocol
python scripts/search_cue_conflict.py score --protocol output/cue_conflict/top2_v1/A/seed1/protocol --candidates single-stage --output output/cue_conflict/top2_v1/A/seed1/run
```

### 任务 3　汇总新 seed，决定是否投入训练

定义名单损失为 `候选池内最高历史 Δm − 名单内最高历史 Δm`，单位为百分点，越小越好。分别在全部九个结构和四个单阶段 G 内重新排序。只在同一候选池内比较。

- 每个 seed 列出三份名单、边界并列、S1-G 是否入围、历史前三中至少一个是否入围、名单损失、预检状态和实际图像数。
- 对有效新 seed 报告命中次数/有效次数、平均和最大损失、每个结构的入围频率。预检通过率的分母为 5。seed 0 单列。补充全九个及移除 S3-P 的 ρ，并列用平均秩。
- 区分按图像重采样的单结构 AUC 区间、换配对 seed 的名单波动和 B 的训练波动。当前结果只保存汇总量。若要估计结构间 AUC 差的区间，需另存逐图逐格得分与计数，在同一图像重采样下计算配对差。

**建议继续到 B 的条件**　至少 4/5 个新 seed 通过预检。全九个池中，线索冲突的平均名单损失低于均匀随机抽两项，且不高于随机像素对 AUC 和冻结 Δm。在四个 G 内，平均损失须低于该池随机名单的精确均值 0.040666… 个百分点。

预检通过数不足时，结论为采样可行性待解决。选型收益未达门槛时，停止扩展训练，将结果限定为探索性观察。交付 `A/per_seed.csv`、`A/summary.json` 和 `A/decision.md`，逐条列出门槛与观测值。

## 四、B 轮　在新结构上检验实际选型收益

### 任务 4　锁定候选池、数据划分与入围名单

1. 查已有实验记录，确认候选的训练成绩未参与方法开发。默认选两处 G、两处 B，沿用 `ALL_MODES` 的相对顺序，依次为 `BBGG BGBG BGGB GBBG GBGB GGBB`。这样可以检验 G 的位置选择。各 stage 的容量可能不同，报告每个结构的可训练参数量。若已有开发重叠，先记录并重定独立候选池，重算预算和随机组合数。
2. 按下表生成带 ID 的 `B/splits.json`。将 1,000 个 meta-val ID 按 `sha256(("cue-top2-v1|" + image_id).encode("utf-8")).hexdigest()` 升序排列，同值按 ID 排序。前 500 个用于冻结评分，后 500 个用于选型。检查互斥、完整覆盖及四任务有效标签量。

| 图像池 | 数量 | B 轮用途 |
|---|---:|---|
| meta-train | 3,998 | 冻结分箱的来源，训练各候选的权重 |
| meta-val 前半 | 500 | seed 0 配对，给六个候选计算三种冻结评分 |
| meta-val 后半 | 500 | epoch 299 计算内部 Δm，从每份名单选一个 |
| 官方 val | 5,105 | 所有内部选择锁定后，评估选型效果 |

原 Stage-1 的 `run_20260907_031808/log_rank0.txt` 记录了 meta-train 训练和 meta-val 选型。A 也使用了 meta-val。B 检验的是新结构上的迁移，两个内部子集已参与前期开发。B 的权重训练规模为 3,998 张，跨方法使用同一训练协议，和历史全量训练的绝对 Δm 分开报告。

3. 为 `preflight` 增加显式的评分 ID 子集，为 `cue_conflict/runner.py::CANDIDATES` 增加 `double-g`。在新协议中记录子集哈希和六个模式的顺序。使用原箱边界、配对 seed 0 和同样的预检，评分图像取实际匹配到的并集。预检未通过时报告缺口，暂停 B。
4. 三种评分各取前二。另加均匀随机结构对照，枚举六个结构中全部 15 种两两组合。独立训练 BBBB 作固定参照，它不占名单名额。将名单、精确分数、并列、对照和入选规则锁入 `B/shortlists.json`。

**训练前的省算力检查**　若线索冲突与随机像素对选出相同的两个结构，按同一内部规则选择的结果必然相同。本轮可直接记录这两者的选型增益为零并结束。与冻结 Δm 的名单重合也须标记。名单次序不影响内部选型。

### 任务 5　接入只用内部数据的训练与选型

原 `cue_conflict/runner.py::export` 要求 81 个候选且只导出各方法第一名。原 `main.py` 会在初始化、周期验证和最终验证时访问验证加载器。B 需要单独的导出与评估入口。

1. 在 `cue_conflict/top2.py` 实现名单导出、内部选型和官方汇总。在 `scripts/search_cue_conflict.py` 增加对应子命令，与现有单胜者流程并存。复用 `kernel_stage_search/export.py::export_mode_seed_configs` 的模式与 seed 去重、C0 及训练配置校验。为 B 导出的配置显式绑定训练与内部验证 ID 清单及哈希。
2. 在 `config.py`、`main.py` 增加显式启用的 B 训练模式，复用 `kernel_stage_search/data.py` 的 `build_train_view`、`subset_by_id` 和 `data/mtl_ds.py` 的训练/验证加载器。训练采用训练增强，内部验证采用确定性变换。初始化、训练中、断点恢复和最终验证都只能进入内部数据加载器。将数据划分身份写入 checkpoint 并在恢复时校验。
3. 每个结构均从同一 C0 初始化，沿用 baseline 的优化器、学习率缩放和 300 epoch 调度，用训练 seed 0、1、2。保存 `ckpt_epoch_299.pth` 和 `internal_endpoint_299.json`，记录结构、seed、epoch、split、配置、C0 与 checkpoint 的哈希，保存四任务原值和成本。全流程统一使用 `cue_conflict/scoring.py::delta_metrics` 及原协议的 Δm 参照。三个 mIoU 保存为比例，法线 mean 用度。
4. **内部选型规则**　对每个结构取三个 seed 的内部 Δm 算术均值。每份名单选均值较高者，精确同分按全局 `ALL_MODES` 顺序。每种方法得到一个固定结构，随机对照的 15 份名单各自得到一个。把内部成绩、胜者及 endpoint 哈希写入 `B/selections.json` 并锁定。

**成本口径**　每种方法的单份名单用 2 个结构、共 6 次训练。为精确比较 15 份随机名单，实验共训练 6 个双 G × 3 个 seed，加上 BBBB × 3，共 21 次。所有重复的结构和 seed 共享权重。先用一个实际运行估算总 GPU 时和 checkpoint 存储量，计入恢复前的耗时。若预算只能覆盖部分名单，记录实际可比范围和缺失项。

### 任务 6　独立读取官方验证集并作出结论

1. 官方评估入口先验证 `B/selections.json` 和关联哈希。用锁定胜者及 BBBB 的 epoch 299 权重做一次官方验证，同一结构/seed 只评估一次。沿用 `kernel_stage_search/reporting.py` 的 checkpoint、身份、单位校验。官方记录标明数据视图，与内部 endpoint 使用不同文件名。这一轮直接评估已有权重。
2. 对训练 seed `s`，记所选结构的官方成绩为 `D(方法, s)`。随机结构对照取 15 份名单各自内部胜者的官方成绩均值，重复胜者按出现次数加权。主比较为线索冲突减随机像素对，另报减均匀随机结构、冻结 Δm 和 BBBB。每项列逐 seed 差、均值、样本标准差及四任务原值。Δm 差用百分点。
3. **建议继续投入的条件**　相对随机像素对和均匀随机结构，平均 Δm 增益分别达到 0.05 个百分点，且各有至少 2/3 个 seed 为正。相对 BBBB 和冻结 Δm 的平均差至少为零。附评分和训练 GPU 时，说明实际收益是否值得这笔成本。0.05 是建议的最低实用增益，需在 B 开始前按可接受的成本确定。
4. 通过时，将结论限定在本批结构、C0、数据和双名额预算。只胜过部分对照时逐项报告。收益不足或跨 seed 方向不稳时结束本轮，保留负结果。同一胜者的配对差为零。三个 seed 共用内部选择结果，15 份随机名单也共享权重，均按描述性结果解释。

## 五、实施验收与交付

在每项代码改动前先写能暴露问题的最小测试，改动后运行相关测试。A 完成后再实现 B。每轮在最后一次影响评分的代码改动后生成新协议，记录阶段版本以便复现。

```shell
python -m unittest discover -s tests -p "test_cue_conflict_*.py" -v
python -m unittest discover -s tests -p "test_kernel_stage_*.py" -v
```

重点覆盖以下回归场景。

- A 的种子隔离、哈希漂移、预检失败、中断恢复、同分截断和 36/6 组历史枚举。
- B 的训练/评分/内部/官方 ID 互斥。给官方加载器设置测试桩，在锁定选择之前被调用即失败。
- 用合成数据构造内部冠军与官方冠军相反的情形。最终结构取内部冠军。调换名单顺序、修改官方分数均不影响选择。
- 校验缺失或重复 seed、错误 epoch、数据视图和 checkpoint 混用。15 份随机名单等权，同结构去重，同胜者差值为零。

交接时优先提供 `A/decision.md`。进入 B 后另交付 `B/splits.json`、`B/shortlists.json`、`B/selections.json`、`B/per_seed.csv`、`B/summary.json` 和 `B/decision.md`。决策页列出实际收益、耗时、偏离计划之处及证据支持的结论。

**当前可写的结论**　在九个单阶段构造的初步实验中，线索冲突 AUC 将历史最佳构造排在并列首位，显示出用于双候选筛选的潜力。其跨抽样稳定性和新结构上的训练收益仍待验证。
