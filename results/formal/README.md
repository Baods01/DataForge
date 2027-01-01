# 正式运行原始证据归档（六次）

本目录只做一件事：把六次正式运行（`mlp-seed-{0,1,2}`、`tabm-seed-{0,1,2}`）的**原始小产物**和仓库相对路径的索引/计时/核验记录保存在 Git 中，供只读核对。它不是汇总表或报告，不比较方法，不做等级判断。

> 本目录保存的是原始六次正式运行，不会被后续重跑或分析改写。后来在本机已有环境按原配置重新跑出的六次，是另一份复核材料，放在 [`results/repro/README.md`](../repro/README.md)，不属于本归档。想看结论与图表请直接读 [`results/analysis/README.md`](../analysis/README.md)。

## 目录内容

```text
results/formal/
├── manifest.json          归档清单：来源、固定输入哈希、逐文件哈希、计时、重算记录、辅助产物登记
├── verification.json      由 `python -m dataforge verify --output results/formal/verification.json` 生成的只读核验记录
├── README.md              本文件
└── runs/<method>-seed-<n>/
    ├── report.json        官方入口的原始报告，字节一致副本
    ├── summary.json       官方入口的原始摘要，字节一致副本
    ├── predictions.npz    train/val/test 正类概率，字节一致副本
    ├── stdout.log         包装器捕获的原始 stdout，字节一致副本
    ├── stderr.log         包装器捕获的原始 stderr，字节一致副本
    └── record.json        原包装器记录的仓库相对路径规范化副本（见下）
```

## 来源与“原样”的含义

- 五个小产物的原始位置（相对仓库根）：
  - `report.json`、`summary.json`、`predictions.npz`：
    `.work/upstream/tabm/tabm-b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c/paper/exp/dataforge-formal-v1/<method>/seed-<seed>-evaluation/0/`
  - `stdout.log`、`stderr.log`：
    `.work/formal/runs/<method>-seed-<seed>/stdout.log`、`stderr.log`
- 上面 5 个文件逐字节复制，未改数、未重排、未重新序列化；`manifest.json` 的 `runs[*].raw_files` 记录每个文件的字节数和 SHA-256，并给出它们在仓库中的相对路径。
- `record.json` 是**规范化副本**，不是原始字节副本：原始 `.work/formal/runs/<key>/record.json` 含本机绝对路径；归档副本把这些绝对路径改写为仓库相对 POSIX 路径（包括命令、解释器、工作目录、配置/输出/日志指针和创建过的父目录），并把配置快照指针指向仓库的 `configs/<key>.toml`。退出码、顺序、时间戳、单调墙钟数值、`perf_counter` 起止值、环境覆盖、PID 和所有哈希字段保持原值。原始记录与原始 `verify.json` 的路径和 SHA-256 记录在 `manifest.json` 的 `runs[*].site` 和归档 `record.json` 的 `source` 中。
- `.gitattributes` 对 `results/formal/**` 设置 `-text`，避免 Git 在检出时把原始证据的 CRLF 改成 LF。`requirements.lock.txt`、`configs/**`、`third_party/**` 同理。

## 不归档的内容

以下内容留在原 `.work` 完整现场，**不在本目录或 Git 中**：

- `checkpoint.pt` 等权重、`DONE` 标记；
- TensorBoard `events.out.tfevents.*` 文件（含官方在 seed 1 额外写出的参数统计 events）；
- 数据、官方缓存、`.venv`、上游完整归档及其历史 `paper/exp`；
- TabM 官方 head-selection 的兄弟目录 `seed-*-best-head-evaluation/0`、`seed-*-greedy-heads-evaluation/0`。

`manifest.json` 仍记录 `checkpoint.pt` 与 `DONE` 的原始字节数和 SHA-256、每次被排除的 TensorBoard event 文件数，以及原现场 `verify.json` 的 97 项检查状态（六次均 valid、无失败项）。因此默认核验不需要也不重新读取 checkpoint；它核对清单、已被归档的原始文件和这些记录之间的一致性。

### TabM 官方 head-selection（辅助产物，不是主结果）

TabM 三次运行由官方 `bin/model.py` 自动产生 best-head / greedy-heads 兄弟目录；普通单头 MLP 按官方条件（`head_predictions['train'].shape[1] > 1`）跳过该分支，没有此类目录。归档不包含它们，只在 `manifest.json:auxiliary.items` 登记原现场的相对位置、`report.json` 的哈希、`heads`（0–31 的整数列表）与 `head_selection_time`。`auxiliary.included_in_main_results` 为 `false`。这些产物不参与主结果或后续主线比较。

## 准确率重算口径（重要）

官方 `paper/lib/metrics.py::_get_labels_and_probs` 对二分类概率使用：

```python
labels = np.round(probs).astype(np.int64)
```

NumPy 使用银行家舍入：保存的 float32 概率恰为 `0.5` 时，标签为 **0（类 0）**。对 [0,1] 内的概率，它等价于“类 1 当且仅当 p > 0.5”，但归档核验直接调用 `np.round`，而不是 `p >= 0.5`。

正式证据中的一个边界实例：`mlp-seed-2` 的 train 预测第 825 号样本（0 基）恰为 float32 `0.5`，真实标签为 `0`。`np.round` 判为类 0，train 准确率重算为 `0.9334079462786794`，与 `report.json` 完全一致；`p >= 0.5` 会判为类 1，得到不同数值（`0.9328483491885842`，差 1 个样本）。其余五个运行、其余 split 没有精确 0.5 平局。`manifest.json` 的 `recomputed_accuracy` 保存每个 split 的 `np.round` 重算值、正确数、精确平局索引/标签，以及重算值与报告值的差（全部为 0.0）。这只是指标口径与证据核对说明，不是方法结果比较。

## 如何复核

在仓库根执行（系统 Python 即可，需 numpy；先设置 `$env:PYTHONPATH = "src"`）：

```powershell
# 只读：仅仓库内归档、配置与锁文件
python -m dataforge verify

# 只读：另外用本地真实标签独立重算准确率（先按 docs/guide.md 的“数据准备与校验”准备数据）
python -m dataforge verify --labels-dir third_party\tabm\paper\data\classif-num-medium-0-wine

# 只读：只复核一次
python -m dataforge verify --run mlp-seed-2
```

2027-01-02 的归档核验结果（详见 `verification.json`）：archive-only 模式下六次全部 valid（每次 61/61 项，归档级 11/11 项）；另用本地真实标签运行 `--labels-dir` 时六次全部 valid（每次 70/70 项，含逐 split 重算与平局标签核对）。`python -m dataforge verify --output results/formal/verification.json` 重新生成的 archive-only 记录与已保存的 `verification.json` 完全一致。`record.json` 的规范化与归档过程由 `python -m dataforge archive` 实现，原始 `.work` 现场不被修改。

### 你应看到什么、下一步去哪

- **预期输出**：不带参数运行时，首行是 `Archive verification (archive-only): runs 6/6 valid; archive checks 11/11`，随后六行都是 `VALID ... checks=61/61`，最后一行是 `RESULT: PASS (all six valid)`，退出码 0；带 `--labels-dir` 时模式变为 `archive+labels`，每次为 `70/70`，结论相同。默认只读，不写任何文件；只有显式加 `--output <路径>` 才会写出机器可读的 JSON。若要在本地另存一份核验结果，建议输出到临时或 `.work` 下的路径，不要随意覆盖本目录已提交的 `verification.json`。
- **如果失败**：命令会列出失败项并以退出码 1 结束（例如本目录文件被改动、manifest 与原始文件不符）；先恢复归档文件，不要改 manifest 或 `verification.json` 去迎合检查。
- **看完原始证据之后**：想直接看汇总、图与定级，打开 [`results/analysis/README.md`](../analysis/README.md)（先给主结果、定级、代价与两张嵌图）；想在本机重跑六次并核对，按 [`docs/guide.md`](../../docs/guide.md) 的“环境与开始之前”“正式复跑”确认前提并运行，再用 `python -m dataforge verify-rerun` 对照本归档，复核记录见 [`results/repro/README.md`](../repro/README.md)。
