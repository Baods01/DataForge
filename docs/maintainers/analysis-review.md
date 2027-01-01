# 内部技术复核记录：正式结果分析证据包与定级结论（t2）

> **内部维护者记录（非入门材料）。** 本文是当时对分析证据包与定级结论的一份技术复核记录，面向维护者，保留历史过程与结论；新读者请从根目录 `README.md` 和 `results/analysis/README.md` 开始，不需要先读本文。
>
> 文件后来从 `results/analysis/REVIEW.md` 移到 `docs/maintainers/analysis-review.md`，以免与读者说明混淆。记录中的章节号、文件路径、哈希与“当时”的状态属于历史快照；与当前公开文档不一致时，以根目录 `README.md`、`results/analysis/README.md` 及其生成脚本为准。原报告引用过不公开的内部口径文档，相关处已改为指向公开的定级规则（当前见 `results/analysis/README.md` 的“口径说明”小节；该 README 后来改为结果先行、章节重排，本文其余历史章节号按历史快照保留）。

- 复核人：independent-reviewer（未参与 `analyze` 实现、测试编写与产物生成）
- 复核对象：`results/analysis/` 证据包（`README.md`、`summary.json`、4 个 CSV、2 张 PNG），`src/dataforge/analyze.py`、`src/dataforge/cli.py` 的 `analyze` 子命令、`tests/test_analysis.py`，以及根 `README.md` 的相应修订
- 复核方式：只读。除新增本复核报告（当时位于 `results/analysis/REVIEW.md`，现移至 `docs/maintainers/analysis-review.md`）外，复核人未修改实现者文件、原始证据、冻结口径或 Git 状态；未训练、未重跑正式实验、未新增种子
- 最终结论：**通过**。未发现需要修订的问题；数值、定级、口径边界、只读性、可重复性与质量检查均成立。文末列出若干仅属浮点末位/记录取整的说明性事项，不影响任何报告值或结论

## 1. 复核范围与只读边界

先读了 analysis 的完成回执、`results/analysis/README.md`（含公开的定级规则）、根 `README.md` 第 2、6 节（并通读其修订差异），以及 `results/formal` 六份 `report.json`、`summary.json`、`record.json`、`manifest.json`。

数值核对没有采用“再跑一遍分析脚本然后相信它的输出”的方式：复核人另写了一个**独立脚本**（放在系统临时目录，不进入仓库），只用 Python 标准库 `json`/`statistics`/`math` 与 `numpy` 直接读取六次运行的原始 JSON 和归档预测、本地冻结标签，从零复算逐次准确率、均值、样本标准差、范围、差值、`D`/`W`、等级、参数量与墙钟倍数、混淆矩阵，再与 `summary.json`、4 个 CSV、README 表格和图逐项对照。该脚本不导入 `dataforge` 的任何模块。

只读性实测：复核前对 `results/formal`、`results/analysis`、`src`、`tests`、`configs` 以及本地工作区的内部文档共 119 个文件记录 SHA-256 基线；完成 `verify`、三次 `analyze`（输出到系统临时目录）、ruff、pytest 后重算，**0 个文件变化**。`git status --porcelain` 在复核前后一致（仅实现者原有的 `README.md`、`pyproject.toml`、`src/dataforge/cli.py` 修改与 `results/analysis/`、`analyze.py`、`tests/test_analysis.py` 未跟踪项）。复核结束时复核报告是复核人唯一新增的文件。

## 2. 独立复算的关键数值

### 2.1 逐次原始值（直接取自六份 report/summary/record）

| run | 测试准确率（小数，report.metrics.test.accuracy，且 == summary.scores.test） | 测试准确率（百分点） | 参数量（report 与 summary 一致） | 墙钟 s（record.wall_clock_seconds） | report.time（旁证） |
|---|---|---|---|---|---|
| mlp-seed-0 | 0.7932960893854749 | 79.3296089385475 | 193106 | 8.514328 | 0:00:05.303210 |
| mlp-seed-1 | 0.7746741154562383 | 77.46741154562383 | 193106 | 13.155848 | 0:00:09.889599 |
| mlp-seed-2 | 0.776536312849162 | 77.6536312849162 | 193106 | 9.370287 | 0:00:06.138969 |
| tabm-seed-0 | 0.8063314711359404 | 80.63314711359403 | 896576 | 13.07828 | 0:00:09.223854 |
| tabm-seed-1 | 0.8100558659217877 | 81.00558659217877 | 896576 | 14.322489 | 0:00:10.497295 |
| tabm-seed-2 | 0.8044692737430168 | 80.44692737430168 | 896576 | 13.302175 | 0:00:09.450589 |

六次运行的 `record.method`/`record.seed`/`record.run_key` 与目录名一致，`report.config.seed` 与种子一致，`exit_code` 全为 0，`report.time == summary.time`，`report`/`summary` 的参数量逐次一致；`record.wall_clock_seconds` 与 `manifest.json` 的 `timing.wall_clock_seconds` 六次全等。

### 2.2 逐方法统计（独立复算，与 summary/CSV/README 逐项一致）

| 方法 | 逐次小数（seed 0/1/2） | 均值（小数） | 样本标准差 n−1（小数） | 范围（小数，最小–最大） | 均值±样本标准差（百分点） | 范围（百分点） |
|---|---|---|---|---|---|---|
| MLP | 0.7932960893854749 / 0.7746741154562383 / 0.776536312849162 | 0.781502172563625 | 0.010256183514499298 | 0.01862197392923659（0.774674–0.793296） | 78.1502±1.0256（78.15021725636251±1.0256183514499317） | 1.8622（77.4674–79.3296） |
| TabM | 0.8063314711359404 / 0.8100558659217877 / 0.8044692737430168 | 0.8069522036002482 | 0.002844553504007322 | 0.005586592178770888（0.804469–0.810056） | 80.6952±0.2845（80.69522036002483±0.2844553504007349） | 0.5587（80.4469–81.0056） |

- 均值：`math.fsum(三次值)/3` 与 `statistics.fmean` 均得 0.781502172563625 / 0.8069522036002482，与 `summary.json` 完全一致；百分点为各次 `accuracy*100` 后再统计，结果与 summary、README 四位小数展示一致（79.3296/77.4674/77.6536；80.6331/81.0056/80.4469；均值 78.1502/80.6952；标准差 1.0256/0.2845；范围 1.8622/0.5587）。
- 标准差用 `statistics.stdev`（分母 n−1）独立复算，与 summary 的 `sample_std` 逐位相等；若误用总体标准差（分母 n）会得到不同值，实现未犯此错。
- 范围 = 最大−最小，独立复算与 summary 逐位相等；README 同时给出范围值与最小–最大端点，端点与逐次值一致。

### 2.3 逐种子差值与冻结定级

| 种子 | MLP 小数 | TabM 小数 | d_i = TabM−MLP（小数） | d_i（百分点，独立复算） | TabM 严格更高 |
|---|---|---|---|---|---|
| 0 | 0.7932960893854749 | 0.8063314711359404 | 0.01303538175046548 | 1.303538175046548 | 是 |
| 1 | 0.7746741154562383 | 0.8100558659217877 | 0.035381750465549366 | 3.5381750465549366 | 是 |
| 2 | 0.776536312849162 | 0.8044692737430168 | 0.027932960893854775 | 2.7932960893854775 | 是 |

- `D = (1.303538175046548 + 3.5381750465549366 + 2.7932960893854775)/3 = 2.545003103662321` 个百分点（独立复算与 summary 完全一致）；判定用四舍五入到 9 位小数为 `2.545003104`。
- `W = 3`（严格 `>` 计数，3/3；无平局）。
- 公开的定级规则（当前见 `results/analysis/README.md` 的“口径说明”小节）：支持 = `D ≥ 0.65` 个百分点且 `W ≥ 2`；部分支持 = `D > 0` 但不满足上条；不支持 = 有效且 `D ≤ 0`；证据不足 = 有效运行不齐/协议破坏/关键记录缺失。代入：`2.545003104 ≥ 0.65` 且 `3 ≥ 2` → **支持（supported）**。
- 代码核对：`constants.METHODS=("mlp","tabm")`、`SEEDS=(0,1,2)`、`FORMAL_ORDER` 恰为 6 项；`grade_result` 仅在 `evidence_valid` 且配对种子数 == 3 时按 `round(D,9)` 判级，阈值常量 `SUPPORT_MIN_D_PP=0.65`、`SUPPORT_MIN_W=2`，与冻结口径一致。`summary.grading.uses_seeds=[0,1,2]`，无额外种子；`no_significance_test=true`、`auxiliary_metrics_used=false`、`new_seeds_added=false`。

### 2.4 参数量倍数与端到端墙钟倍数（分子 TabM，分母 MLP）

| 项目 | 分子（TabM） | 分母（MLP） | 独立复算比值 | summary/README |
|---|---|---|---|---|
| 参数量 | 896576（三次一致） | 193106（三次一致） | 4.642921504251551；差 +703470；相对 +364.2921504251551% | 4.6429 倍；+703,470；+364.29% |
| 端到端墙钟中位数 s | 13.302175（逐次 13.07828 / 14.322489 / 13.302175） | 9.370287（逐次 8.514328 / 13.155848 / 9.370287） | 1.4196123341793054；差 +3.931888 s；相对 +41.96123341793054% | 1.4196 倍；+3.931888 s；+41.96% |
| 逐种子配对墙钟倍数（仅描述） | — | — | seed 0：1.5360319687002895；seed 1：1.088678510119606；seed 2：1.4196123341793054 | 1.536032 / 1.088679 / 1.419612 |
| report.time 中位数 s（仅旁证） | 9.450589（逐次 9.223854 / 10.497295 / 9.450589） | 6.138969（逐次 5.303210 / 9.889599 / 6.138969） | 1.5394423721637949 | 1.539442 |

- 参数量逐方法三次均一致，`n_parameters.consistent=true`，取单一倍数解释成立；分子分母方向正确（TabM/MLP，>1 表示更多/更慢）。
- 主耗时倍数确为“三次中位数之比”，不是逐次比值均值或中位数；逐种子配对结果显示 TabM 3/3 更慢、0 更快、0 持平，与逐次原始值一致。
- `report.time` 在 `summary.json` 中字段名带 `secondary`、`role=secondary_corroboration_only`，在 README 4.4 与根 README 第 6 节均明确标注“旁证、不参与主口径与定级”；主口径倍数只由 `record.wall_clock_seconds` 计算，未被 `report.time` 替代或混用。

### 2.5 混淆矩阵（独立用冻结标签与归档预测复算）

复核人直接读取 `third_party/tabm/paper/data/classif-num-medium-0-wine/Y_test.npy`（shape (537,)，类别计数 272/265；SHA-256 `ecea83e25ad3cba15e22f231b83465830a4b48346de48ded3de95bde500a6b04`，与 `record.json` 的 `data_sha256.Y_test.npy` 一致）与六个 `predictions.npz` 的 `test` 数组，按 `np.round` 取标签后计数：

| run | TN | FP | FN | TP | 正确/总数 | 重算准确率 | 与报告差 | 精确 0.5 个数 |
|---|---|---|---|---|---|---|---|---|
| mlp-seed-0 | 205 | 67 | 44 | 221 | 426/537 | 0.7932960893854749 | 0.0 | 0 |
| mlp-seed-1 | 198 | 74 | 47 | 218 | 416/537 | 0.7746741154562383 | 0.0 | 0 |
| mlp-seed-2 | 196 | 76 | 44 | 221 | 417/537 | 0.776536312849162 | 0.0 | 0 |
| tabm-seed-0 | 212 | 60 | 44 | 221 | 433/537 | 0.8063314711359404 | 0.0 | 0 |
| tabm-seed-1 | 209 | 63 | 39 | 226 | 435/537 | 0.8100558659217877 | 0.0 | 0 |
| tabm-seed-2 | 207 | 65 | 40 | 225 | 432/537 | 0.8044692737430168 | 0.0 | 0 |

与 `summary.json`、`confusion_matrices.csv`、README 4.5 表逐格一致；6/6 重算准确率与报告差为 0，测试划分无精确 0.5 平局。README 对混淆矩阵“仅透明性说明、不新增验收线、不替代准确率”的定位正确。

### 2.6 两套原文参考（单列、未混算）

`summary.literature_references` 两条均为 `is_local_result=false`，各有独立 `id`/`source`/说明，且未进入 `methods`、`comparison` 或 `grading`：

| 来源 | MLP | TabM | 与公开的定级口径 |
|---|---|---|---|
| 论文附录 Table 19（Wine，Single model 列） | 0.7778±0.0153 | 0.7943±0.0124 | 一致 |
| 作者同划分 15 种子旧报告（0 号划分） | 0.790068±0.013063 | 0.803104±0.006314 | 一致 |

README 4.3 表将两者标为“原文侧参考，不是本机结果”，并声明不混算、不相互混算、不用于本机定级；本机数值只来自 `results/formal` 六次运行。第二条的 `source` 明确写出“未由本次分析重新读取作者仓库”，表述诚实。复核人只在仓库内与公开的定级规则（当前见 `results/analysis/README.md` 的“口径说明”小节）对照，未联网重新核对论文原表或作者仓库（外部原文核对不在本机证据包可验证范围内）。

## 3. 执行的命令与实测结果

均在工作目录 `D:\AAA\DataForge`、`$env:PYTHONPATH="src"`、系统 Python 3.12.4 下执行；复核人未执行默认输出到 `results/analysis` 的 `analyze`，而是用 `--output-dir` 指向系统临时目录，以免覆盖实现者产物。

| 命令 | 实测结果 |
|---|---|
| `python -m dataforge verify` | `Archive verification (archive-only): runs 6/6 valid; archive checks 11/11`，六次各 61/61，`RESULT: PASS (all six valid)`，exit 0 |
| `python -m dataforge verify --labels-dir third_party\tabm\paper\data\classif-num-medium-0-wine` | `archive+labels`，6/6 valid，11/11，六次各 70/70，`RESULT: PASS (all six valid)`，exit 0 |
| `python -m dataforge analyze --output-dir <TEMP>\dataforge-review-A`（自动标签） | exit 0；输出 8 个文件；`evidence 6/6 valid (archive+labels)`；MLP 78.1502 pp、TabM 80.6952 pp；`D=2.545 pp, W=3/3; grade=supported (支持)`；parameters ×4.6429、median wall clock ×1.4196；`RESULT: 支持 (evidence valid)` |
| 同上，第二次输出到 `<TEMP>\dataforge-review-B` | exit 0；输出与 A 逐文件 SHA-256 完全相同 |
| `python -m dataforge analyze --labels-dir third_party\tabm\paper\data\classif-num-medium-0-wine --output-dir <TEMP>\dataforge-review-C` | exit 0；输出与 A/B 逐文件 SHA-256 完全相同 |
| 临时 A/B/C 与现有 `results/analysis` 的 8 个文件逐一比较 | 8/8 全部字节一致（含 2 张 PNG 与 README.md） |
| `python -m dataforge analyze --output-dir results/formal` / `--output-dir .` / `--output-dir results` | 三次均被拒绝，exit 2，报错 `refusing to write analysis outputs into the repository root, results/formal or an ancestor of results/formal`；未写入任何文件（基线哈希不变） |
| `ruff check .` | `All checks passed!`，exit 0 |
| `ruff format --check .` | `21 files already formatted`，exit 0 |
| `pytest -q` | `78 passed in 4.46s`，exit 0；`pytest --collect-only -q tests/test_analysis.py` 为 `28 tests collected` |

8 个产物（临时重跑与现有文件一致）的 SHA-256：

| 文件 | SHA-256 |
|---|---|
| accuracy_by_seed.png | b336f9e308e92980d80111bad878c7b7f1a19e9a2af3feec64fbd1d16de365f0 |
| confusion_matrices.csv | 05f84c00fb3d0cb86f8ecdd75bf4074a743ed2118c85f7f66b62e0cc93584949 |
| cost_comparison.png | ec460960143cdd69dc6ef05edbef884fa14cfecdfbd0b9737a7efe02d34207d7 |
| README.md | 98df56bc95a467c39f37264277ec826238ff1573554d1cc98bd023b558913215 |
| seed_differences.csv | cd7c764b1c50cdc3503213db3333809cd312f292d02261552a5040be31c082b7 |
| summary.json | 8e7efd623e773e0ae1e36c1accbaa773542fd3587411a93797fcab100bb70e27 |
| summary_methods.csv | 9670ff808cba5a9bb8c4473735c7aad82782cc208956fabdf40ded158309a567 |
| summary_runs.csv | 0d7c0ca71bc77b3f9646fecf78e55534ecd761d0dda2b89131ed63690e51a3af |

## 4. 逐项检查结论

### 4.1 六次纳入、只用种子 0/1/2、逐次值与统计量

**通过。** `summary.runs` 恰为 `mlp-seed-0/1/2`、`tabm-seed-0/1/2` 六项，全部 `status=valid`；`methods.mlp.seeds` 与 `methods.tabm.seeds` 均为 `[0,1,2]`，`n_valid_runs=3`；`evidence_validity` 为 `all_valid=true`、`all_six_valid=true`、`runs_expected=runs_checked=6`、`valid_runs=6`、`archive_checks=11/11`。逐次准确率、均值、样本标准差（n−1）、最小/最大、范围、小数与百分点换算经独立复算全部一致（见 2.1–2.2）；CSV 与 README 的舍入展示（4 位小数百分点、6 位小数准确率）正确，未只报最好一次，也未混入其他种子或运行。混淆矩阵表只用测试划分，六个 `test` 预测形状均为 537。

### 4.2 参数量、端到端墙钟与倍数方向

**通过。** 参数量逐次取自 `report.n_parameters` 并与 `summary.n_parameters` 核对一致，MLP 三次均 193106、TabM 三次均 896576；端到端墙钟逐次取自 `record.wall_clock_seconds`（并与 manifest 计时一致，且等于 `perf_end−perf_start` 六位小数取整），MLP 三次 8.514328/13.155848/9.370287 s、中位数 9.370287 s；TabM 三次 13.07828/14.322489/13.302175 s、中位数 13.302175 s。参数倍数 4.642921504251551（TabM÷MLP）、耗时中位数倍数 1.4196123341793054（TabM 中位数÷MLP 中位数）分子分母与数值均正确；绝对差、相对百分比、逐种子配对倍数亦一致。`report.time` 六次值与中位数（MLP 6.138969 s、TabM 9.450589 s、比值 1.539442）仅作另名旁证，未进入主倍数或定级。

### 4.3 d_i、D、W、定级与结论措辞

**通过。** `d_i` 先算小数差再乘 100 得百分点，三个值与独立复算逐位一致；`D=2.545003103662321 pp`、判定值 `2.545003104 pp`、`W=3/3`。按冻结规则（D≥0.65 pp 且 W≥2）等级为“支持（supported）”，实现代码的分支、阈值、证据有效性前置条件与 9 位小数防浮点边界处理均与冻结口径一致，不存在用辅助指标、显著性检验或新增种子改级。结论措辞方面，`summary.tradeoff.answer_zh` 与 README 第 4.4、5 节均把结论限定在“本固定划分、本配置、本机条件与种子 0/1/2”“这组三跑”，明确写出 TabM 参数量 4.64 倍、墙钟中位数 1.42 倍且逐种子 3/3 更慢，并声明“以准确率为先、且可接受上述参数与耗时开销为前提”“不能外推为普遍值得”“不做显著性检验”“不把本次均值优势说成稳定、普遍的优势”“不否定整篇论文或全部效率主张”；未发现“统计显著”“稳定普遍更优”“否定论文”等夸大表述。按冻结门槛认为本组三跑收益抵得上代价，与“支持”等级的含义及协议要求的收益/代价数值回答一致，且前提与边界写明。

### 4.4 原文参考单列、图表与脚本生成

**通过。** 两套参考值在 `summary.literature_references` 中各自单列、`is_local_result=false`，与冻结口径文件一致，未参与任何本机统计、倍数或定级；README 4.3 与第 5 节明确其非本机结果、不混算，并说明样本量/随机性/计时环境不同。本机结果、原文参考、设置差异（README 4.3/5、根 README 第 3/9 节）分开呈现。代码审阅确认：`_save_accuracy_figure` 的逐种子折线与均值±样本标准差只读取 `summary.methods[*].test_accuracy.percent`；`_save_cost_figure` 的参数量柱、墙钟散点与中位线只读取 `summary.methods[*].n_parameters/wall_clock_seconds` 与 `comparison`；全部由原始记录经同一内存汇总生成，没有手填数值。目视检查两张 PNG：准确率图 MLP 79.33/77.47/77.65、TabM 80.63/81.01/80.45，均值标注 78.15%±1.03 pp 与 80.70%±0.28 pp；代价图参数量 193,106 与 896,576（TabM/MLP=4.643×）、墙钟六点 s0 8.51/s1 13.16/s2 9.37 与 s0 13.08/s1 14.32/s2 13.30、中位数 9.370/13.302 s、比值 1.420×，均与原始值及表一致。`summary_runs.csv`、`summary_methods.csv`、`seed_differences.csv`、`confusion_matrices.csv` 的逐行数值也经程序解析后与独立复算一致。

### 4.5 只读性、可重复性、根 README 一致性与命令通过情况

**通过。** 代码层面，`analyze.py` 只从 `results/formal` 读取 `report.json`/`summary.json`/`record.json`/`predictions.npz`（及 `manifest.json`、`verification.json` 的哈希用于溯源），本地冻结标签可用时读取 `Y_test.npy`（并校验哈希）用于混淆矩阵；不导入 torch、不启动子进程、不训练、不访问网络。写操作只发生在解析后的输出目录（`out.mkdir`、`write_json`、4 个 CSV、2 张 `savefig`、`README.md`），且 `_resolve_output_dir` 拒绝仓库根、`results/formal`、其内部或其祖先目录（实测 exit 2）。实测三次运行（自动标签两次、显式标签一次）输出 8 个文件与现有产物逐字节一致；运行前后 119 个基线文件 0 变化。根 README 已同步修订：删去了“这里不汇总、不比较、不给出等级”的旧表述，将汇总表/图移出“范围之外”，新增 5.3 节、第 2 节第 5 类职责、第 6 节“只在 results/analysis 由 analyze 生成”、第 7 节目录树、第 8 节分工与第 9 节边界，未发现残留的自相矛盾语句；tests 数（78）、文件数、章节编号（5.1–5.7）与实际一致。`ruff check .`、`ruff format --check .`、`pytest -q`、`python -m dataforge verify`、`python -m dataforge analyze` 均实测通过，exit 0；`tests/test_analysis.py` 含 28 个用例，覆盖全部定级分支与 0.65 阈值边界、W 严格计数与平局、均值/n−1 标准差/范围、百分点换算、仅种子 0/1/2、六次全部纳入、字节级重跑、缺记录→证据不足、篡改准确率拒绝、混淆矩阵重算、拒绝写入原始归档、显式标签目录校验、无标签仍可定级。

## 5. 说明性事项（均不构成需修订问题）

1. **浮点末位**：`summary` 的均值用 `math.fsum` 计算。若改用 `statistics.mean`（基于精确分数求和），MLP 小数均值为 0.7815021725636251（summary 为 0.781502172563625，差 1.1e-16），TabM 小数均值为 0.8069522036002483（summary 为 0.8069522036002482，差 1.1e-16）；百分点均值与“小数均值×100”之间也相差 1 ulp；墙钟相对增幅用 `(比值−1)×100` 得 41.96123341793054（summary 值），用“绝对差÷MLP×100”得 41.961233417930536。这些差异在 1e-16 量级，远小于报告展示精度（4 位小数百分点/2 位小数百分比）与 0.65 pp 的判定门槛，不影响任何数值、舍入展示或定级；`D` 与判定值两种算法一致。
2. **墙钟记录取整**：`record.wall_clock_seconds` 是 `wall_clock_perf_end − wall_clock_perf_start` 的 6 位小数记录（例如 mlp-seed-1 原始差为 13.1558477、记录值 13.155848），与 manifest 记录一致；分析直接使用记录值，正确且可追溯，不视为误差。
3. **依赖声明**：`pyproject.toml` 新增 `matplotlib>=3.8`，系统 Python 实测 matplotlib 3.10.5 可用；`requirements.lock.txt` 未改动，根 README 明确“分析不安装新包、不改训练环境锁文件”，一致。
4. **外部原文核对**：论文 Table 19 与作者 15 种子旧报告两套值只与仓库内冻结口径文件核对一致，未联网重读论文或作者仓库；`summary` 已明确第二条为“按项目冻结口径记录、未由本次分析重新读取作者仓库”，不冒充本机结果。

## 6. 结论

**通过。** 未发现数值错误、口径混用、定级不符、结论夸大、原文参考冒充本机结果、不可复跑或质量门禁失败。证据包可以提交为正式结果分析证据包；根 README 与 `results/analysis/README.md` 的适用边界与公开规则一致。
