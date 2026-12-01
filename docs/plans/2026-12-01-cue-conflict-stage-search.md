# 用线索冲突选择多任务 PEFT 构造的代码修改计划

**目标**　在同一份冻结的 `C0` 上，对完整的四阶段 B/P/G 构造计算线索冲突 AUC、普通像素对 AUC 和冻结 Δm。用正式训练的终点成绩检验这三种方法选出的构造。

**实现路径**　在 `feat/cue-conflict-stage-search` 增加独立评分入口，沿用 PyTorch、NumPy、现有 PASCAL 数据视图、stage 开关和正式训练配置。先验证采样和读数，再给候选排名。下面的角度、采样距离、配额和特征距离是首版建议，均需在读取候选分数前锁定。

## 一、固定比较对象和数据

- **构造。** 四个 Swin stage 各取 B（task-prompt 与 group-LoRA）、P（task-prompt）或 G（group-LoRA）。先用 `BBBB` 和八个单 stage 替换的已有配置打通流程。正式评分默认按 `product("BPG", repeat=4)` 枚举 81 个构造，三个方法使用同一张候选表，完整同分按这张表的顺序处理，并保留并列名单。
- **任务和参照。** 从解析后的固定分组读取伙伴，分别为 `semseg ↔ human_parts` 和 `normals ↔ sal`。文中的“独有”和“共有”均相对同组的另一个任务。实际 group rank 从 resolved YAML 读取，分别是 16 和 48。PASCAL 的 normals 和 sal 来自项目的蒸馏标注，记录其来源。
- **权重。** 继承 `configs/stage_ablation/swin_t/resolved_baseline.yaml`。本地已核对 `post_affinity_checkpoint.pth` 的 SHA256 为 `b05959165782d239377e0ab144ff52f6426c3f0327c4851235ba75ff67e20281`。通过 `utils.load_checkpoint(..., initialization_path=...)` 应用正式的 shared-to-group 映射，完整加载 decoder。KISS 的 `load_scoring_model` 要求另行训练的 `M_B`，本方法有独立的 C0 加载入口。
- **数据。** 已有 `meta_split.json` 列出 3,998 张 meta-train 和 1,000 张 meta-val 图像。建议仅在 meta-train 以图像和标签确定匹配阈值、检查配额，在 meta-val 的确定性 eval-transform 视图生成评分清单。这里的 meta-val 属于官方 train，曾用于分组开发。官方 val 仅用于锁定构造后的正式评估。本地配置路径下缺少 `PASCAL_MT/ImageSets/Context/{train,val}.txt`，真实覆盖率须在有完整数据的环境测量。

## 二、先确定一个训练样本怎样得分

以目标任务为 `t`，同组伙伴为 `u`。一个像素对含同一图像的两个不同位置。两端都必须有这两个任务的有效标注。复用 `kernel_stage_search.data.valid_labels`，保留无人体部件标注图像的 ignore 语义。分类标签按相等或不等判断；法线先单位化，以 `acos(clip(dot, -1, 1))` 算角度，建议 ≤10° 为稳定、≥30° 为变化，中间区间舍弃。对调目标和伙伴后重新解释同一坐标。

| 像素对在目标任务中的用途 | 目标任务 | 同组伙伴 | 例子，以人体部件为目标 |
|---|---|---|---|
| 独有变化，正例 | 变 | 稳定 | 头与躯干 |
| 共有变化，正例 | 变 | 变 | 人与背景，且两侧均有有效标注 |
| 只有伙伴变化，干扰 | 稳定 | 变 | 两种非人体语义区域，部件标签均为有效背景。调换任务后，头与躯干也属于这一行 |
| 视觉纹理干扰 | 稳定 | 稳定 | 同一部件内跨越明显条纹 |

**匹配。** 建议在 448 输入上，从水平、垂直方向和 8、16、32 像素间距开始。将 eval-transform 的 RGB 逆归一化到 [0,1]，取端点 3×3 邻域的平均 RGB，以两端均值的欧氏距离度量局部对比度。按间距在 meta-train 上拟合对比度分箱；纹理干扰取同间距对比度的上四分位。正例和干扰在同图、同方向、同间距、同对比度箱内组成一条比较记录，保存实际对比度差。将上四分位再细分，记录每个箱的范围和两侧分布，避免把全部强边缘塞进同一个宽箱。

**区域内部。** 单列“两端及连线都在稳定区域”的纹理干扰。沿连线检查两项标签和有效掩码，分类任务逐点与首端比较，法线逐点与首端比较稳定角。建议至少一半的纹理干扰来自这个层，并按图像限制重复取样。这样衣服内部的条纹会进入主评分。正例也允许两端落在各自区域内部，用较长间距覆盖跨区域响应。

**配额和覆盖率。** 每个任务有 2 种正例 × 2 种干扰，共 4 个格子。先以每格 128 条匹配比较、至少 16 张不同图像、每图每格最多 8 条为起点，固定 seed=0，不放回抽取同格重复记录。预检输出候选池、匹配后计数、独立图像数、间距和对比度分布，以及区域内部占比。缺格直接报告任务、格子和缺口。配额或匹配规则如需调整，在模型排名前修改并生成新协议；未达到锁定配额的运行只输出覆盖报告。

**读数。** 在 `model.decoders.decoders[task]` 注册 `forward_pre_hook`，取得该任务经过 downsampler 的四张特征图。对每张图按标签像素中心双线性采样，`align_corners=False`、边缘复制。设 `z_s(p)` 为第 s 层在 p 处采样的通道向量经 L2 归一化后的结果（分母下限 1e-8）。首版距离为四层 `||z_s(p) − z_s(q)||² / 2` 的等权均值。每层单算距离，避免通道多的层因拼接而占更大权重。保持图像和坐标在相同的 resize 几何下。

**主分数。** 每条匹配记录比较正例与干扰的特征距离，大于计 1，等于计 0.5，小于计 0。这是给定匹配条件的排序概率。先求每格均值，再对两种干扰等权得到每个任务的独有 AUC、共有 AUC。两种 AUC 各占一半，最后对四个任务等权，得到候选总分。保存四任务分项、总分、同分率和按图像重采样得到的区间。区间中同一图像的所有记录一同抽取，各候选共用重采样索引。

## 三、两个对照怎样保持可比

1. **普通随机像素对 AUC。** 保持同一批图像、每格数量、目标任务正负性、双方标签有效性，以及间距、方向、对比度箱和内部纹理配额。只把涉及任务分歧的像素对换掉：原“目标变、伙伴稳”的位置从目标变化池随机取，原“目标稳、伙伴变”的位置从目标稳定池随机取。抽这两类替代对时不按伙伴变化筛选，允许随机抽中自然分歧。共有变化和双稳定纹理对沿用原记录。两臂使用相同的匹配 AUC 公式，记录随机臂实际分歧比例。这项比较回答“按任务分歧选样本，是否比普通选样本多提供信息”。
2. **冻结 Δm。** 对评分清单锁定的同一组图像，使用完整有效标签图和同一轮前向的四个任务输出。复用 `evaluation.evaluate_utils.get_output` 和 `PerformanceMeter`，再调用 `compute_delta_m.compute_delta_m`。显式传 `semseg,human,saliency,normals` 四个别名。三个 mIoU 从 fraction 转一次百分数，法线用 `mean` 的度数，方向取负。默认将仓库 `PAPER_ST_DEFAULTS` 的对应四项作为锁定参照，记录数值和来源。保留原始精度用于排名，输出原指标便于复算。

三个方法共用 C0、候选顺序、图像和数值环境。比较各方法选出的构造，不能仅凭某个候选的线索冲突 AUC 大于 0.5 判定方法有效。

## 四、按文件实施

| 顺序 | 计划改动 | 交付与验收 |
|---|---|---|
| 1. 固定协议 | 新增 `configs/cue_conflict/swin_t_pascal.yaml`、`cue_conflict/__init__.py`、`cue_conflict/protocol.py`。评分 YAML 独立读取并引用 resolved baseline。给 `kernel_stage_search/data.py` 的 `load_source_split`、`build_train_view` 增加可选的 split 来源参数，现有调用沿用默认值。 | `preflight` 在构建 dataset 前检查必需文件。验证 train/val ID 无交集、四任务及 rank、C0 哈希。协议记录输入内容、配置、代码版本和数值环境；改动任一评分要素会使旧结果失效。 |
| 2. 构建样本 | 新增 `cue_conflict/pairs.py`，实现 `classify_pair`、`build_matched_plan` 和 `build_random_control`。复用现有训练侧视图、有效掩码和样本指纹。 | 输出 `pair_plan.json` 与 `coverage.json`。逐条保存图像 ID、目标/伙伴任务、双方坐标、匹配箱、比较记录 ID、真实标签关系及随机对照的替换关系。换候选不得重新抽样。先用头/躯干、外轮廓、条纹的合成场景逐条核对方向。 |
| 3. 加载和读取特征 | 新增 `cue_conflict/features.py`，实现 `load_c0_model`、任务 decoder 输入 hook 和多尺度距离。复用 `models.build_model`、`build_mtl_model`、`temporary_stage_modes`、`scoring_numerics`。 | 用 `eval()`、`requires_grad_(False)`、`inference_mode()` 运行原生 `model(images)`。一次完整前向供两个 AUC 和 Δm 取值，按批释放特征图。检查各 head 恰被调用一次、hook 异常后可移除、模型参数和 buffers 的摘要不变。 |
| 4. 计算分数 | 新增 `cue_conflict/scoring.py`。按匹配记录计算两臂 AUC，按图像累计全图指标，输出原始计数、单位和 Δm。 | 手算例得 1、0.5、0；常量特征总分为 0.5；复制某任务全部记录不改变四任务权重。验证单图批与多图批的结果一致。当前 sal 路径会 squeeze batch 维，须用这个回归用例覆盖 `get_output` 与 `evaluation/eval_sal_no_beta.py` 的整条路径，按需要在这两处保留显式批维。 |
| 5. 运行与排名 | 新增 `scripts/search_cue_conflict.py` 和 `cue_conflict/runner.py`，提供 `preflight`、`score`、`export`、`summarize`。 | 每个候选生成一份含三种评分的完整记录；以协议、样本清单和模式为键原子写入。中断后只复用验证完整的记录。所有预定候选完成后生成 `rankings.csv` 和 `winners.json`，保存分项、并列、图像数和前向成本。 |
| 6. 正式比较 | 在 `cue_conflict/runner.py` 接入导出和汇总。将 `kernel_stage_search/export.py` 内通用的逐模式/seed 生成 YAML 逻辑提成可复用函数，保留 KISS 原有胜者校验。复用 `kernel_stage_search/reporting.py` 的终点和身份校验。 | 导出 BBBB 和三个胜者，从 C0 分别用 seed 0/1/2 训练 300 epoch，同一模式/seed 只训练一次。沿用 `main.py` 已有的 `formal_endpoint_299.json`。汇总四任务、最终 Δm，以及冲突胜者对两个对照胜者的同 seed 差值。 |

## 五、验证顺序和结果解释

1. **合成测试。** 新建 `tests/test_cue_conflict_pairs.py`、`tests/test_cue_conflict_features.py`、`tests/test_cue_conflict_scoring.py`、`tests/test_cue_conflict_runner.py`。覆盖 255/无效法线、10°/30° 边界、条纹、同一头躯干边界对两个任务的相反含义、像素中心对齐、随机对照配额和 Δm 单位。构造 RGB 对比度可完全匹配的合成样本，要求仅按对比度排序的读数为 0.5。加入一次中断恢复及胜者重合去重训练的测试。
2. **真实数据预检。** 先看 `coverage.json` 中 16 个格子，特别是有效人体部件图上的 semseg 独有变化，以及有效法线与显著性边界的交集。报告单凭 RGB 对比度排序的匹配 AUC，及每格实际对比度差。如果对比度仍能区分正负例，先在 meta-train 调整匹配再锁定试验。真实样本清单和阈值须在候选前向前写盘。
3. **小规模贯通。** 对同一批样本依次运行 `BBBB → PBBB → GBBB → BBBB`，确认返回 BBBB 时特征和预测复现，检查切换前后的实际特征差、logit 差和并列率。如果 C0 上若干构造响应完全相同，记录无法区分的候选；若所有候选都无法区分，应先报告该 C0 上的可辨识性结果。随后完成九个已有构造的三路评分。
4. **正式筛选与反证。** 锁定协议后给 81 个候选评分，封存三份排名，再运行胜者与 BBBB 的正式训练。以相同 seed 的 epoch 299 官方 val Δm 为主结果，同时列四任务原值、逐 seed 差和均值。冲突与随机选中同一构造，或两者训练终点没有可分辨的改善，本轮不支持分歧采样的增益。对冻结 Δm 胜者做同样比较。若已有全部九个初始构造在相同协议下的真实终点，可另外比较三种分数与终点 Δm 的秩相关；只训练胜者时，结论限定为胜者选择效果。

拟定的验证命令，按项目根目录执行。前三条单元测试覆盖新增逻辑、KISS 回归和正式模型路由；后四条对应未来的实验入口。

```powershell
python -m unittest discover -s tests -p "test_cue_conflict_*.py" -v
python -m unittest discover -s tests -p "test_kernel_stage_*.py" -v
python -m unittest discover -s tests -p "test_mtlora_prompt.py" -v
python scripts/search_cue_conflict.py preflight --cfg configs/cue_conflict/swin_t_pascal.yaml --output output/cue_conflict/protocol
python scripts/search_cue_conflict.py score --protocol output/cue_conflict/protocol --candidates single-stage --output output/cue_conflict/pilot
python scripts/search_cue_conflict.py score --protocol output/cue_conflict/protocol --candidates all --output output/cue_conflict/full
python scripts/search_cue_conflict.py export --run output/cue_conflict/full --output output/cue_conflict/formal
```

正式训练按导出清单逐个运行 `torchrun --standalone --nproc_per_node=1 main.py --cfg <导出的 YAML> --disable_wandb`。全部唯一模式/seed 的终点齐备后，运行 `python scripts/search_cue_conflict.py summarize --formal-dir output/cue_conflict/formal`。报告注明配额与角度阈值的选取数据、实际独立图像数以及所有筛选方法共享的前向成本。
