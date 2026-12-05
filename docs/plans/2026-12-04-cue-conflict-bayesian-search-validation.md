# 线索冲突 AUC 与离散贝叶斯结构搜索完整测试计划

**目标**　在固定的冻结评分次数下，检验离散贝叶斯搜索能否更早找到线索冲突 AUC 高的结构，以及选出的结构经过等预算训练后，官方验证集 Δm 能否提高。

**实验单位**　一次查询给一个完整的四阶段结构打分。主方法每次只向搜索器返回该结构实测的线索冲突 AUC。预算耗尽后，从已测结构中取前二，各用 3 个 seed 训练，在内部验证集选定一个结构，最后比较官方成绩。

**执行起点**　2026-12-04，分支 `feat/cue-conflict-stage-search`，当前提交 `1ca30748`。A 轮已有结果。历史盲回放、前瞻搜索与正式训练均列为后续工作。工具沿用 PASCAL-Context、Swin-T、PyTorch、NumPy 和项目的 unittest。

## 1. 实验路线与预算

| 阶段 | 候选池与可见预算 | 回答的问题 | 新增正式训练 |
|---|---|---|---:|
| A，已完成 | 九个已知结构，每个配对 seed 已有完整评分 | 固定 AUC 的双候选筛选能否通过原稳定性门槛？ | 0 |
| 历史盲回放 | 每个历史 seed 只向策略揭示九个中的五个 | 提议、计费、并列和停止规则是否可复现？ | 0 |
| B，原计划的主验证 | 六个双 G，每条策略最多实测四个，留两个训练名额 | 贝叶斯提议能否胜过同预算随机提议？选型之后能否提高 Δm？ | 完整精确对照共 21 次 |
| C，81 结构扩展 | 四阶段 B/P/G 共 81 个，每条搜索轨迹实测 12 个，留两个名额 | 在更大空间中，每条轨迹只有九次自适应或随机提议时，收益是否仍存在？ | 单独运行最多 33 次，按结构与 seed 去重 |

B 保留原计划的候选池、数据分工、双名额和训练上限。新增的 4/6 预算让“接下来测谁”能影响名单。C 使用仓库已有类别搜索的 12/81 默认预算。两轮的初始点、随机数规则和通过门槛均为本次设计值，执行前登记。默认先做 B。若预算覆盖 C，在查看 B 的新分数前一并登记 C，两轮均锁定内部胜者后再统一读取官方成绩。

### A 轮给出的起点

五个新配对 seed 全部通过预检。九结构池中，线索冲突 AUC 的平均名单损失为 **0.0842** 个百分点，随机抽两个结构为 **0.147917**，随机像素对 AUC 为 **0.1550**，冻结 Δm 为 **0.3146**。这里的损失等于池内最高历史 Δm 减去名单内最高历史 Δm。四个单阶段 G 内，线索冲突为 **0.040200**，随机名单为 **0.040667**，通过余量只有 **0.000467** 个百分点。历史成绩取各结构最佳轮，五个新 seed 中线索冲突名单在全九池命中历史冠军 1 次。A 支持按原门槛进入 B。贝叶斯提议效率与 epoch 299 实际选型收益均待检验。[A 轮决策](../../output/cue_conflict/top2_v1/A/decision.md) · [逐 seed 记录](../../output/cue_conflict/top2_v1/A/per_seed.csv) · [原双候选计划](2026-12-02-cue-conflict-top2-validation.md)

## 2. 锁定数据、结构和评分函数

**结构与模型。** 模式串从 S1 到 S4。B 同时启用 task-prompt 和 group-LoRA，P 仅启用 task-prompt，G 仅启用 group-LoRA。沿用 448 输入、四任务固定分组 `semseg ↔ human_parts`、`normals ↔ sal` 和 group rank 16/48。所有候选加载同一冻结 C0，SHA256 为 `b05959165782d239377e0ab144ff52f6426c3f0327c4851235ba75ff67e20281`，核对加载后的状态摘要。记录每个结构的可训练参数量。[基础配置](../../configs/stage_ablation/swin_t/resolved_baseline.yaml)

| 数据 | 图像数 | 用途 |
|---|---:|---|
| 原 meta-train | 3,998 | 提供既有对比度箱边界，正式训练各结构的权重 |
| 原 meta-val 前半 | 500 | 在固定像素对上给被提议的结构打分 |
| 原 meta-val 后半 | 500 | 用 epoch 299 的三 seed 内部 Δm 选一个结构 |
| 官方 val | 5,105 | 全部预定内部胜者锁定后，评估各胜者和 BBBB |

沿用原分割规则，对 1,000 个 meta-val ID 按 `sha256(("cue-top2-v1|" + image_id).encode("utf-8")).hexdigest()` 升序排列，同值按 ID 排序。在模型评分前保存四份 ID 清单及哈希、互斥与覆盖检查、训练侧三个子集的四任务有效标注量。预检可读取官方 val 的 ID 以查交集，官方图像、标签和指标在最终评估时使用。旧 meta-val 曾用于 Stage-1 开发与 A 轮，因此 B 的外推对象是新结构。B、C 训练均使用 3,998 张图。B 开始前核对六个候选的训练成绩是否参与过开发，如有重叠，记录来源并在揭分前重新界定候选池及预算。

**固定像素对。** 使用 seed 0 原协议的 28 个 RGB 对比度箱、每个间距的纹理阈值与 meta-train 覆盖报告。仅在评分侧 500 张内以配对 seed 0 生成一次清单。间距为 8/16/32 像素，方向为水平或垂直，法线夹角 ≤10° 为稳定、≥30° 为变化。正例为目标任务独有或与伙伴共有的变化，干扰为仅伙伴变化或双稳定的强纹理。每条比较的两对像素在同图、同方向、同间距、同对比度箱内匹配。[评分配置](../../configs/cue_conflict/swin_t_pascal_fine_contrast.yaml) · [采样定义](2026-12-01-cue-conflict-stage-search.md)

**真实数据预检。** 每个采样臂有 4 任务 × 2 类正例 × 2 类干扰，共 16 格。每格 128 条，至少 16 张独立图，每图每格最多 8 条。纹理格至少一半干扰位于稳定区域内部。两臂各 2,048 条，记录实际图像并集。两臂在对应 meta-train 参照和新评分子集上的全局 RGB 排序 AUC，其 95% 图像 bootstrap 区间均须包含 0.5（1,000 次，bootstrap seed 0）。任一条件失败就交付 `coverage_only` 和逐格缺口，终止此协议。变更配额或样本划分需登记新版本。

**实测主分。** 冻结前向读取每个任务 decoder 入口的四层特征。在像素中心采样并将向量 L2 归一化，每层距离取两端向量差的平方和除以 2，四层等权。对每条锁定比较，正例距离大于、等于、小于干扰距离分别记 1、0.5、0。每格先取均值，16 格再等权平均，得到 `scores.conflict.auc`。保留各格胜/平/负数、各任务独有/共有 AUC、并列率和逐图重采样区间。一个结构的一次完整评分同时产生随机像素对 AUC 和全图冻结 Δm，便于不同策略复用前向。[评分实现](../../cue_conflict/scoring.py)

## 3. 离散贝叶斯搜索怎样决定下一次查询

1. **初始化。** B 池按全局 `product("BPG", repeat=4)` 的相对顺序列为 `BBGG BGBG BGGB GBBG GBGB GGBB`。固定前两个 `BBGG → BGBG` 为公共起点，均计入预算，之后依次提议两个新结构。C 池用全部 81 个，公共起点为 `BBBB → PPPP → GGGG`，之后提议九个。每个策略从空历史开始。A 的历史分数及其他策略已访问的结构均不作为初始观测。
2. **拟合。** 把每个 stage 当作类别。结构核为 `k(x,x′) = exp(−Hamming(x,x′))`，Hamming 距离是四个位置中不同的个数。用本策略已揭示的实测目标值做标准化，标准差低于 `1e-12` 时标准化值置零。沿用 float64 GP、观测噪声方差 `1e-6`，Cholesky jitter 从 `1e-10` 递增至 `1e-4`。模型噪声和 GP 后验标准差用于提议，图像 bootstrap 区间单独报告。[仓库代理模型](../../kernel_stage_search/surrogate.py)
3. **提议并观测。** 对池内所有未测结构计算 `UCB(x) = μ(x) + 2σ(x)`，取最大值，精确并列取全局枚举顺序靠前者。保存提议和所依据的历史，再请求该结构的实测分。主策略只接收 `(模式, scores.conflict.auc)`，追加观测后重新拟合。逐次进行，直至获得四个或十二个不同结构的完整分数。系数 2 和核参数事先锁定。[GP-UCB 方法来源](https://arxiv.org/abs/0912.3995)
4. **截取前二。** 仅在本策略实测过的候选中，按本策略的原始未舍入分数降序取两个不同结构。精确同分沿用全局枚举顺序，保存跨越第二名边界的全部并列项。禁止按 UCB 排最终名单。B 的 BBBB 只作训练参照。C 的 BBBB 既占初始查询，也可进入名单。

例如，B 在取得 `BBGG` 和 `BGBG` 两个实际 AUC 后，才从剩余四个中提议第三个。第四次提议读取前三个实测 AUC。最终只在这四个已测结构中选两个。这样能分别查出“没测到好结构”和“测到了却没将它排进前二”。

## 4. 对照设计与搜索效率

| 方法 | 下一个结构怎么选 | 什么分数决定前二 | 比较用途 |
|---|---|---|---|
| 主方法 | 离散 GP-UCB | 线索冲突 AUC | 完整流程 |
| 随机提议 | 同起点后，从剩余结构均匀无放回抽取 | 同一线索冲突 AUC | 主对照，单独测提议策略的收益 |
| 随机像素对 | 独立的 GP-UCB，只接收本臂实测值 | 随机像素对 AUC | 比较挑选冲突样本带来的端到端收益 |
| 冻结任务指标 | 独立的 GP-UCB，只接收本臂实测值 | 冻结 Δm | 比较另一种结构评分目标 |
| 直接抽两个结构 | 从全池均匀抽两个，无冻结查询 | 两个直接入围 | 衡量投入冻结评分的整体价值 |
| BBBB | 固定结构 | 直接进入正式训练 | 同协议训练参照 |

三种按预算查询的对照与主方法使用相同的候选池、初始点、图像、每条轨迹查询预算和两个训练名额。随机像素对臂沿用既有匹配对照，放宽替代对的伙伴变化条件。冻结 Δm 对同一图像并集用四任务全图标签算分。为了单独检查评分函数，再在主方法实际访问的同一组结构上按三种实测分数各重排一次，单列名单重合度。该诊断不增加训练名额。

**B 的随机基线可精确计算。** 随机提议固定两个公共起点后，还能从四个结构中选两个，共 6 个等概率终局子集。计算按步曲线时枚举 12 条等概率有序轨迹。每条轨迹都按实测冲突 AUC 取前二，再用同一内部规则选型。直接随机入围则枚举全六池的 15 份等概率双结构名单。两种基线分别取期望，名单或胜者重复时保留其概率权重。

**B 的审计顺序。** 先在线运行三条 GP 轨迹并锁定提议日志和名单，再由独立评分入口补齐六个结构中仍缺的记录，用于随机策略盲回放和全六穷举参照。回放器每次只能调用“给指定模式返回该臂分数”的接口。对全六分别按三种评分取前二，重建原 B 方案，按第 5 节选型，报告从六次查询降到四次后省下的成本和终点差。这三份穷举名单单列为六次查询的参照。所有 B 查询合计至多产生六份唯一完整评分，每条预算策略只获知四份。分别报告每策略逻辑查询数、跨策略实际前向数及审计补测成本。

**C 的随机基线预登记一次实际轨迹。** 随机提议使用固定 `numpy.random.Generator(PCG64(0))`，对全局有序的 78 个剩余模式取随机排列的前九个。直接抽两个使用独立的 `PCG64(1)`，取全 81 排列的前两个。登记 NumPy 版本及排列哈希。四条预算轨迹各查 12 次，共 48 次逻辑查询，三公共初始点跨臂共享，最多实测 39 个唯一结构。直接随机双名额不需要冻结评分。C 对随机策略的端到端差值仅代表这次预登记抽样。按结构标明其是否在 A 或 B 出现过。

**效率指标。** 从公共起点完成时开始，逐步记录已测最高及第二高冲突 AUC、模式和累计前向/GPU 耗时。B 在独立审计后，计算每一步到全六最高 AUC 的差、到全六前二平均 AUC 的差，以及对全六前二的命中数。同时给出分值并列的命中范围和固定破同分名次。对随机提议取相同步数的精确期望，以第 4 次查询后“前二平均 AUC 的差”为预定主效率指标，越小越好。C 在步数 3、6、9、12 报告实测曲线，主比较取第 12 步的前二平均 AUC。C 未观测部分的全局最优和全局损失记为未知。

## 5. 正式训练、内部选型与官方验收

1. **锁定名单后导出。** B 为覆盖两个精确随机对照，训练全部六个双 G 和 BBBB，每个结构 seed 0/1/2，合计 `(6+1)×3 = 21`。每种方法实际可支配的单份名单仍为两个结构、六次训练。C 训练四条搜索轨迹的名单、一个直接随机名单和 BBBB 的并集，至多 `(4×2+2+1)×3 = 33`。跨方法或跨轮只在模式、seed、C0、split、配置和训练身份全部相同时复用。
2. **训练与终点。** 统一从 C0、epoch 0、同一优化器和学习率调度训练 300 epoch。只对 3,998 张训练图像应用训练增强。初始化、周期评估、恢复和最终评估均绑定内部验证加载器。记录 `ckpt_epoch_299.pth` 和 `internal_endpoint_299.json`，校验结构、seed、epoch、split、C0、配置和 checkpoint 哈希。缺失某个 seed 时保留未完成状态。四任务指标采用协议的 Δm 参照，semseg 67.21、human_parts 61.93、sal 62.35、normals 17.97。三个 mIoU 存比例、换算一次百分数，法线 mean 用度、误差下降代表改善。
3. **内部选一。** 每个结构取三个 seed 的内部 Δm 算术均值。每份名单选均值较高者，同分取全局枚举靠前者。所有方法及随机对照的固定胜者、选择理由、内部端点哈希写入 `selections.json`。三 seed 共用一个选定结构。官方评估入口验证已登记轮次的全部选择文件后，对各胜者和 BBBB 的对应 checkpoint 去重评估，保存单独的 `official_endpoint_299.json`。
4. **主比较。** 每个训练 seed 计算“主方法所选结构的官方 Δm 减去随机提议＋同一 AUC 所选结构的官方 Δm”，单位为百分点。B 的随机项按 6 个终局子集等权，先对各名单做内部选择，再取胜者的官方成绩均值。直接随机按 15 份名单同样计算。另报主方法减随机像素对、冻结 Δm、直接随机及 BBBB 的逐 seed 差、均值、样本标准差、正差数和四任务原值。相同胜者的差精确为零，单组重合时其他比较照常完成。
5. **怎样作出结论。** 新增“提议有收益”的判断要求主效率指标严格胜过同预算随机提议，且官方主比较平均至少 **+0.05 个百分点**、至少 **2/3** 个 seed 为正。沿用旧计划的完整方案门槛，主方法相对随机像素对和直接随机也分别达到同样的实用增益，相对冻结 Δm 和 BBBB 的平均差均 ≥0。逐项列观测值和是否通过。若只改善前二 AUC，结论仅支持搜索代理分更有效率。若终点有收益但主效率指标未过，报告终点差并保留提议机制未获验证的判断。三 seed 和枚举名单共享权重，结果作配对描述，0.05 是投入门槛。耗时分别报告预检、诊断、实际打分、缓存、审计、训练与最终评估。

## 6. 实施顺序、回归测试与交付

所有新增产物写入 `output/cue_conflict/bo_top2_v2/`。现有 `preflight --reference --pair-seed`、`score --candidates single-stage|all` 和历史回算已经实现。现有 `export` 要求全 81 评分且只导出各臂第一名。以下为新版需要实现和验收的接口。

| 顺序 | 涉及文件 | 验收动作与预期 |
|---|---|---|
| 1. 固定设计及评分子集 | `scripts/search_cue_conflict.py`、`cue_conflict/protocol.py`、`cue_conflict/runner.py` | 在新清单锁定池、顺序、起点、预算、seed、门槛、split 与哈希。给 preflight 增加评分 ID 子集。旧入口仍可回归。500 张评分图中实际入选的每个 ID 必须属于该子集。 |
| 2. 接通提议器与单结构评分 | 新建 `cue_conflict/search.py`，复用 `kernel_stage_search/surrogate.py::posterior` 和 `cue_conflict/scoring.py::evaluate_candidate` | 将本臂标量适配到 GP。现有 `propose` 要求 81 池和固定三起点，B 使用显式池和起点校验。合成表逐步手算 UCB，对照选择路径。检查全同分、非有限值、重复、池外候选、预算边界及返回恰好两个实测结构。C 在相同数值输入下与已有 81 池提议器一致。 |
| 3. 隔离可见信息并支持恢复 | `cue_conflict/search.py`、`cue_conflict/runner.py`、新建 `tests/test_cue_conflict_search.py` | 缓存按评分协议、配对清单、C0 状态及模式校验，搜索状态另绑定策略、目标字段和配置。原子保存 pending 提议、评分哈希、实际观测顺序及成本。命中缓存仍计一次逻辑查询。模拟在提议后、评分写盘后分别中断，恢复后的下一提议、名单和预算与连续运行一致。失败计实际成本，恢复时重试原提议。成功观测才扣查询预算。 |
| 4. 历史盲回放 | `scripts/analyze_cue_conflict_top2.py` 提供已有历史基准。在新搜索测试中加入只按模式揭分的回放器 | 用 A 的 seed 0–5 各自的九结构记录，固定起点 `BBBB → PBBB → GBBB`、预算 5，seed 0 单列。预算 9 时重现原三种评分的完整双候选名单。改写未查询项或本臂不可见字段后，验证下一提议相同。改变已见标量的合成例可令提议改变。历史 Δm 只在轨迹封存后加入报告。该回放用于查错，不据此调核或阈值。 |
| 5. 六结构审计和公平基线 | `cue_conflict/search.py`、`tests/test_cue_conflict_search.py` | 验证预算 4 有两次后续提议，预算 6 重现全六实测前二。验证 12 条有序随机轨迹折合 6 个终局子集，直接入围有 15 份名单，各自权重和为 1。跨臂预填缓存不改变搜索轨迹。不同模式实测并列时记录全部边界项。全池同分时代理效率差为零。 |
| 6. 训练导出及选型 | 新建 `cue_conflict/top2.py`、`tests/test_cue_conflict_selection.py`，接入 `config.py`、`main.py`、`kernel_stage_search/export.py::export_mode_seed_configs` | 导出双名额与独立数据视图，检查同结构同 seed 去重。用桩令提前构建官方评估加载器即失败。构造内部和官方冠军相反的用例，检查胜者取内部均值。拒绝 split 漂移、缺失或重复 seed、错误 epoch/checkpoint，验证随机名单重复胜者权重及同胜者零差。 |

**命令顺序。** 下列路径以项目根目录为起点。前两条是当前已有的回归套件。其余子命令及 `--score-ids` 是拟实现的验收接口。默认 B 的命令如下。执行 B+C 时，第一步用 `--suites B,C`，对 C 同样执行搜索，导出和选型按总清单处理。预检使用能解析本机完整 PASCAL 路径和 C0 的配置。

```powershell
python -m unittest discover -s tests -p "test_cue_conflict_*.py" -v
python -m unittest discover -s tests -p "test_kernel_stage_*.py" -v
$v2 = "output/cue_conflict/bo_top2_v2"
python scripts/search_cue_conflict.py lock-design --suites B --output $v2
python scripts/search_cue_conflict.py replay --design "$v2/design.json" --archive output/cue_conflict/top2_v1/A
python scripts/search_cue_conflict.py preflight --cfg configs/cue_conflict/swin_t_pascal_fine_contrast.yaml --reference output/cue_conflict/protocol_fine_contrast --pair-seed 0 --score-ids "$v2/score_ids.json" --output "$v2/protocol"
python scripts/search_cue_conflict.py search --design "$v2/design.json" --protocol "$v2/protocol" --suite B
python scripts/search_cue_conflict.py export-top2 --design "$v2/design.json" --output "$v2/formal"
foreach ($entry in (Get-Content -Raw "$v2/formal/formal_runs.json" | ConvertFrom-Json).runs) {
    torchrun --standalone --nproc_per_node=1 main.py --cfg $entry.config --disable_wandb
    if ($LASTEXITCODE -ne 0) { throw "Training failed for $($entry.run_id)" }
}
python scripts/search_cue_conflict.py select-internal --formal-dir "$v2/formal"
python scripts/search_cue_conflict.py evaluate-official --formal-dir "$v2/formal"
python scripts/search_cue_conflict.py summarize-top2 --formal-dir "$v2/formal"
```

**交付与完成条件。** 提供 `design.json`、`splits.json`、评分 ID 清单、`coverage.json`、评分协议及像素对哈希。每轮保存各臂逐步提议、μ/σ/UCB、实测分、缓存与成本记录，另交 `search_curves.csv`、`shortlists.json`。训练交付去重后的 `formal_runs.json`、内部与官方 epoch 299 端点和 `selections.json`。最后用 `per_seed.csv`、`summary.json`、`decision.md` 给出两项结果。一项是相同查询次数下两种提议策略找到的前二 AUC 差值，另一项是内部选型后的官方 Δm 差值和 GPU 时。缺哪个阶段的证据，就在该项记录未验证。

## 7. B 轮 RGB 配对修订

原版 B 轮的 500 张评分图预检止于 `coverage_only`。两臂 16 格均满额，随机像素对照的 RGB 排序 AUC 为 0.525879，95% 区间为 [0.504754, 0.546495]。将原结果保留在 `output/cue_conflict/bo_top2_v2/`。

新版登记 `rgb-gap-v1`。两臂的最终正例与干扰必须位于原来的同图、同方向、同间距、同箱内，且实际 RGB 对比度之差的绝对值不超过 `ε_gap`。替代对继续依据目标任务关系和两任务端点的有效性抽样。两端同时替换时以两个替代对的差判断，通过的比较才进入两臂。沿用原 500/500 划分、每格配额、纹理内部占比、搜索预算和通过门槛。

沿用原 28 箱和训练侧每个间距的第一、第三四分位数，按 `ε_gap = α × IQR_gap` 计算阈值。预登记 `α ∈ {0.05, 0.10, 0.20}`，在 3,998 张 meta-train 上按升序重新配对并测 RGB，锁定第一个同时满足原配额和两臂 RGB 门槛的 α。`calibration.json` 与 `calibration/` 保存试验结果、报告和配对哈希。三个 α 都未通过时，交付 `coverage_only`。训练侧锁定后，在原 500 张评分图上按同一阈值做预检。评分侧未通过时，同样交付 `coverage_only`。

在服务器执行新版预检。以下为 Bash 命令。

```bash
v3=output/cue_conflict/bo_top2_v3
python scripts/search_cue_conflict.py lock-design --suites B --pairing rgb-gap-v1 --output "$v3" &&
python scripts/search_cue_conflict.py preflight --cfg configs/cue_conflict/swin_t_pascal_fine_contrast.yaml --reference output/cue_conflict/protocol_fine_contrast --pair-seed 0 --score-ids "$v3/score_ids.json" --output "$v3/protocol"
```

看到 `preflight completed` 后，用 `search --design "$v3/design.json" --protocol "$v3/protocol" --suite B` 继续。训练和验收沿用第 6 节命令，将产物目录换成 `$v3`。
