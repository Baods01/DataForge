# DataForge

**DataForge 是什么？** 它是一个小型、可核对的表格二分类对比工程：在一个固定的红酒数据集上，用官方代码和六份官方配置，让普通 MLP 与 TabM 在种子 0、1、2 下各训练一次，保存六次运行的原始小产物，并提供只读核验、汇总分析，以及在本机已有环境里重新运行六次并核对结果的入口。

**给谁看？** 第一次接触这个仓库的人、验收结果的读者，以及想确认数字是否可信或在本机重跑的读者。你不需要先读过任何内部讨论；选下面三条路线之一开始即可。

**先把三个词说清楚**

- **MLP**（多层感知机，multi-layer perceptron）：最普通的前馈神经网络基线，这里由两个全连接块组成。
- **TabM**：Gorishniy 等人提出的表格深度学习方法，在一个网络里并行放置多个预测头、共享计算并合并输出；这里用的是官方普通 TabM 配置（`k=32`，4 个块）。
- **比较目的**：在同一个数据划分、同一套训练配方下，看 TabM 的平均测试准确率是否高于 MLP，以及为此多用了多少参数、端到端多花了多少时间。它不是调参比赛，也不重新研究这两种方法。

**结果先知道**：按事先约定的工程门槛，本机种子 0、1、2 的结果等级为“支持”（`supported`）：TabM 的平均测试准确率高于 MLP，代价是更多参数和更长的端到端耗时。具体准确率、波动、比值、前提与不适用范围全部由脚本写在 [`results/analysis/README.md`](results/analysis/README.md)，本文件不手抄这些数值。等级只是对“本机上 TabM 平均准确率是否更高”的工程判断，**不是显著性证明**。

## 三条阅读路线

| 你想做什么 | 从哪里开始 | 需要准备 | 大约耗时 |
|---|---|---|---|
| **只看结果和图表** | [`results/analysis/README.md`](results/analysis/README.md)（汇总表、两张图、定级解释） | 什么都不用装，也不用运行命令 | 几分钟阅读 |
| **核对已提交的六次原始记录** | 本文 §5.2 的 `verify`，配合 [`results/formal/README.md`](results/formal/README.md) | 系统 Python 与已安装的 numpy，设置 `PYTHONPATH` | 秒级 |
| **在本机重跑六次并核对** | §3 确认前提 → §5.5 正式复跑 → §5.6 `verify-rerun` → [`results/repro/README.md`](results/repro/README.md) | 已有的 `.venv`、已准备的数据、可用的 NVIDIA GPU | 本次六次合计约 77 秒，随机器负载变化 |

> 本仓库是工程与证据底座，不是课程报告。想看已有环境这次重跑与归档是否一致，直接读 [`results/repro/README.md`](results/repro/README.md)：六次数值与归档一致，只有计时不同。原始正式证据始终在 [`results/formal/`](results/formal/README.md)。

## 1. 项目做什么、固定了哪些条件

项目在一个固定划分上做受控的小范围检验：官方预处理的 Wine 二分类数据（11 个数值特征，训练/验证/测试为 1787/230/537 条）上，比较官方调参的普通 MLP 与普通 TabM，在种子 0、1、2 下各运行一次，保存参数量与端到端墙钟耗时，再把结果与代价列清楚。

| 项目 | 固定条件 |
|---|---|
| 论文 | Gorishniy, Kotelnikov, Babenko. *TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling*. ICLR 2025 |
| 官方代码 | <https://github.com/yandex-research/tabm>，Apache-2.0，提交 `b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c` |
| 入口 | 未修改的官方 `paper/bin/model.py`；训练、验证、早停和指标均由官方代码执行 |
| 主方法 | `configs/tabm-seed-{0,1,2}.toml`：普通 TabM，`k=32`、4 个块、块宽 480、dropout 0 |
| 唯一基线 | `configs/mlp-seed-{0,1,2}.toml`：普通 MLP，2 个块、块宽 432、dropout 0 |
| 数据 | 官方 `data.tar` 中唯一的 `classif-num-medium-0-wine`，不混入其他数据集或 Wine 划分 |
| 运行数 | 2 种方法 × 3 个种子 = 6 次，顺序固定为 mlp 0/1/2 → tabm 0/1/2 |
| 共同训练设置 | 官方配置原样：batch 32、AdamW、patience 16、`n_epochs=-1`、梯度裁剪 1.0、AMP；只用验证集早停和选最佳轮次 |

范围之外：第二个基线、第二个数据集、额外种子、调参搜索、额外消融、最终课程报告正文或 PPT。显著性检验也不做：只有三个固定种子，结论只限本固定数据划分、本配置、本机条件。汇总表、图与定级只在 `results/analysis/` 的证据包中由脚本生成。

## 2. 两种方法如何比、项目代码做了什么

官方 `paper/bin/model.py` 读取一份 TOML 配置，在 `paper/`（固定上游子集位于 `third_party/tabm/paper/`）下工作，完成数据加载、训练、验证早停、checkpoint 重载、最终评测和结果写出。本项目**不修改、不插桩**这些上游文件；项目自有代码在 `src/dataforge/`，只在外面做六件事：

1. **准备数据**（`prepare-data`）：校验 `data.tar` 的 SHA-256，只安全提取 `classif-num-medium-0-wine` 的 8 个文件并逐个核对哈希。
2. **来源检查**（`check-provenance`）：核对 `third_party/tabm/`、`configs/`、`requirements.lock.txt` 的固定哈希。
3. **固定入口运行**（`run`）：先核对上游文件、配置和环境锁的来源哈希，再以 `third_party/tabm/paper/` 为工作目录启动官方入口；原样保存 stdout/stderr、退出码、命令和计时记录。正式模式只接受六份官方配置的字节一致副本，强制顺序、拒绝覆盖已有产物、不自动重试。
4. **归档核验**（`verify`）：从仓库读取原始六次正式归档 `results/formal/`，只读核对文件哈希、配置与报告、summary 与报告、预测数组、计时、日志和核验记录；给出 `--labels-dir` 时再用真实标签独立重算准确率。
5. **复跑核验**（`verify-rerun`）：只读检查本机重新跑出的六次记录与官方输出，逐种子与 `results/formal` 的归档结果比较；它不改写归档，也不改分析结论。
6. **只读结果分析**（`analyze`）：以 `results/formal/` 的六次原始证据为唯一本机结果来源，生成 `results/analysis/` 下的 `summary.json`、汇总 CSV、准确率与代价对比图、逐种子测试混淆矩阵、两套原文参考与定级说明。它先调用 `verify` 判断证据是否有效，不训练、不重跑、不改原始证据，也不写课程报告。

```text
configs/*.toml ──┐
third_party/tabm/paper/{bin/model.py, lib/*.py, pixi.toml} ──┤ 官方代码原样执行
third_party/tabm/paper/data/classif-num-medium-0-wine（忽略） ─┘
                                  │
                    dataforge run（薄包装、原始日志、端到端计时）
                                  │
          ┌───────────────────────┴────────────────────────┐
          ▼                                                ▼
 .work/dataforge/runs/repro-v1/（记录与日志，忽略）   third_party/.../exp/dataforge-repro-v1/（官方输出，忽略）
          │                                                │
          └──────────────── verify-rerun（只读）──────────┘
                                  │  对照
                          results/formal/（原始六次正式归档，入库）
                                  │
                       ┌──────────┴──────────┐
                       ▼                     ▼
                 verify（只读）        analyze（只读）──→ results/analysis/（入库）
```

**计时口径**：包装器用 `time.perf_counter()`，从调用 `Popen` 前一刻开始，到 `wait()` 返回后一刻结束；覆盖解释器启动、导入、数据加载、完整训练、每轮验证、早停、最佳 checkpoint 重载、收尾评测、TabM 官方 head-selection（若执行）和写出完成标记。不含安装、下载、人工操作、配置快照或事后核验。官方 `report.time` 是入口内部 timer，只作旁证，不是端到端墙钟。

## 3. 开始之前：你需要什么、哪些已经验证

### 3.1 按你要做的事看前提

| 你要运行的东西 | 需要的条件 | 缺了会卡在哪 |
|---|---|---|
| `check-provenance`、`verify`、`verify-rerun` | 系统 Python ≥ 3.11 与已安装的 numpy；`PYTHONPATH=src`。不需要 `.venv`、GPU 或完整数据；`verify-rerun` 需要本机已有复跑产物（本地标签可选） | 缺 numpy 时命令在导入阶段就失败；缺复跑产物时 `verify-rerun` 报失败并列出缺失项 |
| `analyze` | 上面这些，再加 matplotlib（画图用） | 缺 matplotlib 时会在生成图时失败；缺本地标签则退回 archive-only 分析（见 §5.3） |
| `pytest`、`ruff` | 系统已安装的 `pytest`、`ruff`；测试不需要 `.venv` 或完整数据 | 命令不存在；不会影响训练环境 |
| `prepare-data` | 官方 `data.tar` 已下载到本地（例如 `.work/downloads/data.tar`） | 压缩包不存在时退出码 1 并报 `archive not found`；哈希不符会拒绝提取 |
| `run`（冒烟或正式复跑） | 仓库根已有 `.venv`，数据已按 §4 准备好，有可用的 NVIDIA GPU 与驱动 | 缺 `.venv` 时退出码 2 并报 `training interpreter not found ...`；缺数据时官方入口会在数据加载阶段失败 |

本仓库只使用本机已有的 `.venv`、已有数据和已有依赖；**没有验证过全新环境的从零安装**，因此这里不提供安装命令或安装教程。没有 `.venv` 的读者仍可以走前两条阅读路线，或运行不需要训练的 `verify`、`analyze`、`pytest`。

### 3.2 已经验证过的本机训练环境（`.venv` 不入库）

- 正式运行和本次复跑使用的解释器是仓库根下被 `.gitignore` 排除的 `.venv`（Python 3.12.4，Windows 11，NVIDIA GeForce RTX 4060 Laptop GPU 8 GB）。
- [`requirements.lock.txt`](requirements.lock.txt) 是该环境的 `pip freeze --all` 48 行原样副本（含 `pip`、`setuptools`），原始字节 SHA-256 为 `69024649…c29c`，按 LF 归一化后 SHA-256 为 `da1ea76d…f78a`。关键版本包括 `torch==2.2.0+cu118`（CUDA build 11.8）、`numpy==1.26.3`、`scikit-learn==1.3.2`、`scipy==1.11.3`、`tensorboard==2.15.2`、`delu==0.0.25`、`rtdl_num_embeddings==0.0.11`、`rtdl_revisiting_models==0.0.2`。完整清单只看锁文件。
- 上游 `paper/pixi.toml` 描述的是 Linux 上的 Pixi 环境（Python 3.10.12、torch 2.0.1 等），与本机 Windows Python 3.12.4 + torch 2.2.0+cu118 并不逐项相同。本机运行是在这个现有 Windows 环境中完成的，环境差异记录在原始现场证据里；本仓库不把两者说成同一个环境。
- **不要把 ruff、pytest、matplotlib 等开发/分析工具装进 `.venv`。** 训练环境保持与锁文件一致；核验、分析和测试使用系统已有工具。

### 3.3 “可复跑”指什么、不指什么

- **已验证、可以复跑**：在这台已有 `.venv` 和已有冻结数据的环境中，按原六份官方配置、原种子、原顺序重新运行六次，并用 `verify-rerun` 判断结果是否有效、是否与归档一致。本次实际跑通六次，逐种子准确率和参数量与归档精确一致，计时不同（记录见 [`results/repro/README.md`](results/repro/README.md)）。
- **未验证、不在仓库已验证范围**：在没有 `.venv` 的全新机器上从零安装依赖、重建环境、换用其他 GPU/驱动/操作系统。`requirements.lock.txt` 是现有环境的版本记录，不是经过验证的全新安装脚本。缺 `.venv` 时只有训练类命令不可用；只读核验、分析和测试仍可在系统 Python 环境运行。

文档里的命令都在仓库根执行；`python` 指系统 Python，`run` 默认启动 `.venv\Scripts\python.exe`。先设置一次源码路径：

```powershell
$env:PYTHONPATH = "src"
```

`pytest` 已通过 `pyproject.toml` 设置源码路径；Ruff 只检查项目自有代码与测试，`third_party/`、`results/`、`configs/` 等不参与格式化。

## 4. 数据从哪里来、如何校验

- **来源**：TabM 官方数据入口 [`rototoHF/tabm-data`](https://huggingface.co/datasets/rototoHF/tabm-data) 的 `data.tar`。把下载文件放在被 `.gitignore` 排除的 `.work/downloads/data.tar`（也可放其他位置，用 `--archive` 指定）。仓库不附带数据，也不会替你联网下载。
- **固定身份**：`data.tar` 为 1,034,147,840 字节，SHA-256 `d8038250c20a83f241bab822c32b71c622c032b8c25559e9ab26caeafca5385d`。这是本地留痕值，未见上游公布的公开校验值可对照。
- **提取内容**：只提取 `classif-num-medium-0-wine` 的 8 个文件（`info.json`、`READY`、`X_num_{train,val,test}.npy`、`Y_{train,val,test}.npy`）到 `third_party/tabm/paper/data/classif-num-medium-0-wine/`；数据目录被忽略，永不提交。完整压缩包不整包解压。
- **命令**（会先核对整包 SHA-256；已有目标且哈希不符时拒绝覆盖；已有目标且全部匹配时只做校验）：

```powershell
python -m dataforge prepare-data --archive .work\downloads\data.tar
```

- **会写什么**：第一次提取会在 `third_party/tabm/paper/data/` 下创建数据目录并写入上述 8 个文件；之后目录已完整时不写文件，只核验。不写 `results/`，不改锁文件。
- **预期输出与成功标志**：退出码 0。首次提取打印以 `extracted:` 开头的一行；数据已存在且匹配时打印 `already_prepared:`。本机实际看到的是：

  ```text
  already_prepared: classif-num-medium-0-wine -> third_party/tabm/paper/data/classif-num-medium-0-wine (8 files, data.tar sha256=d8038250c20a83f241bab822c32b71c622c032b8c25559e9ab26caeafca5385d)
  ```

- **校验通过的固定事实**：训练 1787 条（标签 0/1 为 896/891）、验证 230 条（109/121）、测试 537 条（272/265），共 2554 条、11 个数值特征。`info.json` 标为 `binclass`。逐文件 SHA-256 记录在 [`results/formal/manifest.json`](results/formal/manifest.json) 的 `frozen.dataset.files` 与 `src/dataforge/constants.py`。
- **下一步**：有了标签后可以用 `verify --labels-dir` 独立重算准确率（§5.2），或运行 `analyze` 得到带混淆矩阵的完整证据包（§5.3）；要训练则继续 §5.4 冒烟或 §5.5 正式复跑。
- **来源与许可**：原始数据为 UCI Wine Quality（CC BY 4.0）；本数据是 Grinsztajn 等人的表格基准转换版（OpenML 数据集 44091，版本 8）；实际取数使用 TabM 官方 `data.tar` 分发包。DataForge 不自制、不拥有该数据，也不另行授权；详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

## 5. 命令：开始条件、会写什么、成功看什么

以下都在仓库根执行，并假定已设置 `$env:PYTHONPATH = "src"`。`python` 指系统 Python（需已安装 numpy，`analyze` 还需要 matplotlib）；`run` 默认启动 `.venv\Scripts\python.exe` 并用它执行官方入口。

### 5.1 来源自检：check-provenance

**开始条件**：只需仓库内的固定文件、系统 Python 与 numpy，不启动训练。**会写什么**：不写任何文件。

```powershell
python -m dataforge check-provenance
```

核对 9 个固定上游文件、6 份正式配置、1 份非正式冒烟配置、`requirements.lock.txt` 的字节哈希和来源映射。本机实际输出：

```text
Provenance check: 27/27 passed
RESULT: PASS (fixed upstream subset, official configs, smoke config and lock)
```

**成功标志**：退出码 0，`27/27 passed` 与 `RESULT: PASS ...`。任何一项不符都会列出失败项并返回 1；此时不要继续运行或改哈希记录，先恢复固定输入。**下一步**：运行 §5.2 核验归档，或直接读分析结果。

### 5.2 只读核验六次正式归档：verify

**开始条件**：系统 Python 与 numpy；默认只读仓库文件，不要求数据或 `.venv`。**会写什么**：默认不写文件；只有加 `--output` 才把 JSON 写到指定路径（建议写临时或 `.work` 下的路径，不要覆盖已入库的 `results/formal/verification.json`）。

```powershell
# 只用仓库内归档与配置（不要求数据或 .venv）
python -m dataforge verify

# 另用本地真实标签独立重算准确率（需先按第 4 节准备数据）
python -m dataforge verify --labels-dir third_party\tabm\paper\data\classif-num-medium-0-wine

# 只核验一次
python -m dataforge verify --run tabm-seed-1

# 把机器可读核验记录另存到本地工作区（示例路径，不覆盖归档记录）
python -m dataforge verify --output .work\dataforge\verification-check.json
```

- 默认（archive-only）逐个读取 6 次归档，核对归档文件哈希、配置与 `report.config`、summary 与报告、指标有限性和 support、预测形状/dtype/范围、日志与计时记录、训练事实的内部一致性、被记录的 `np.round` 重算结果以及精确 0.5 平局索引。它不需要 Wine 原始数据。
- `--labels-dir` 读取 `Y_train.npy`、`Y_val.npy`、`Y_test.npy`，按官方 `np.round` 口径独立重算每个 split 的准确率，并与 `report.json` 和归档核验记录对照。
- **预期输出与成功标志**：默认打印 `Archive verification (archive-only): runs 6/6 valid; archive checks 11/11`，六行 `VALID ... checks=61/61`，最后 `RESULT: PASS (all six valid)`，退出码 0。带 `--labels-dir` 时模式为 `archive+labels`，每次 `70/70`，结论相同。只核验一次时（本机实测）：

  ```text
  Archive verification (archive-only): runs 1/1 valid; archive checks 11/11
    VALID   tabm-seed-1 checks=61/61
  RESULT: PASS
  ```

  任一检查失败会列出失败项并返回退出码 1。`--output` 写出的归档核验记录是确定性的、含仓库相对路径的 JSON。
- **下一步**：想直接看汇总与定级，读 [`results/analysis/README.md`](results/analysis/README.md) 或运行 §5.3；想自己重跑，先确认 §3 前提再走 §5.5，之后用 §5.6 对照本归档。

### 5.3 只读结果分析：analyze（汇总、图、效率代价与定级）

**开始条件**：系统 Python、numpy、matplotlib；不训练、不需要 `.venv` 或 GPU。**会写什么**：只向 `--output-dir` 指定目录写入 8 个文件；默认目录是 `results/analysis/`，是已入库的生成物，**试跑请先写到临时目录，别覆盖已提交证据包**。

```powershell
# 推荐先写到被忽略的临时目录查看
python -m dataforge analyze --output-dir .work\dataforge\analysis-try

# 可选：显式指定标签目录和输出目录（默认会自动使用本地已准备好的标签）
python -m dataforge analyze --labels-dir third_party\tabm\paper\data\classif-num-medium-0-wine --output-dir .work\dataforge\analysis-try

# 维护者确认要更新入库证据包时，才写到默认位置（会整体重写 results/analysis/）
python -m dataforge analyze
```

- 该入口先调用只读核验判断证据是否有效（本地固定标签可用时为 `archive+labels`，否则为 `archive-only`），再统计测试准确率（逐次值、算术均值、样本标准差 n−1、范围，同时给小数与百分点）、逐种子差值 `d_i` 与 `D`/`W`、实际参数量与 `record.json` 的端到端墙钟（逐次值与三次中位数），按固定规则给出等级，并把两套原文参考单列。官方 `report.time` 只另名作旁证，不参与主口径耗时倍数或定级。
- 产物：`summary.json`、`summary_runs.csv`、`summary_methods.csv`、`seed_differences.csv`、`confusion_matrices.csv`、`accuracy_by_seed.png`、`cost_comparison.png` 与由脚本生成的 `README.md`。逐种子测试混淆矩阵只在本地固定标签可用时计算，仅作透明性说明，不新增验收线；无标签时该列留空并在 `summary.json` 中注明。
- **预期输出与成功标志**（本机实测，输出到临时目录）：首行 `Analysis written: .work\dataforge\analysis-try (8 files); evidence 6/6 valid (archive+labels)`（实际目录名随 `--output-dir` 变化），随后给出 MLP/TabM 的均值与标准差、`D`、`W`、等级以及参数/墙钟倍数，最后 `RESULT: 支持 (evidence valid)`，退出码 0。证据有效但等级为“不支持”或“部分支持”时仍退出 0；证据无效、定级为“证据不足”时退出码 1，但仍会写出证据包。
- **干净克隆没有标签时**：直接运行默认命令会生成 archive-only 版本，准确率、效率与等级仍可生成，但 `confusion_matrices.csv` 只有表头、混淆矩阵为空，文件与本目录已提交的完整版不同。要得到与已提交版本一致的产物，先按 §4 准备标签并核对默认路径，再运行；详见 [`results/analysis/README.md`](results/analysis/README.md) 第 1 节。
- 脚本不训练、不重跑、不新增种子，不写入 `results/formal/`；拒绝把输出目录设为仓库根、`results/formal` 或其祖先目录。同一输入与环境下重复运行得到字节一致的产物。`results/analysis/README.md` 是生成物，要改说明或图请改 `src/dataforge/analyze.py` 再重跑，不要手改产物。
- **下一步**：打开输出目录的 `README.md` 读结果；需要核验原始归档见 §5.2；需要核对本机复跑见 §5.6。分析结论只限本固定划分、本配置、本机条件与种子 0、1、2，不做显著性检验，不把局部结果扩大为对论文全部主张的判断。

### 5.4 非正式 1-epoch 冒烟：run --smoke

**开始条件**：已有 `.venv`、数据已按 §4 准备好（或可由官方代码从数据目录构建缓存）；会短暂运行官方入口做 1 轮训练，不是正式实验。**会写什么**：官方输出、记录与日志都在被忽略的 `.work/dataforge/smoke-v1/` 下；官方代码还可能按 `data.cache=true` 在 `third_party/tabm/paper/cache/` 生成本地缓存（忽略）。不写 `results/formal/`。

```powershell
python -m dataforge run --method mlp --seed 0 --smoke --config configs/smoke/mlp-seed-0-1epoch.toml
```

- 该命令用仓库中的薄包装调用固定上游入口；冒烟配置是官方 `configs/mlp-seed-0.toml` 的副本，**只把 `n_epochs` 从 -1 改为 1**，其余字段不变（来源见 [`configs/PROVENANCE.json`](configs/PROVENANCE.json)）。它只用于验证入口可运行，不是正式协议，不进入 `results/formal/`，也不参与分析。
- 默认输出：`.work/dataforge/smoke-v1/output/mlp/seed-0-evaluation/0/`（含 `report.json`、`summary.json`、`predictions.npz`、`DONE`、`checkpoint.pt`、TensorBoard events 与训练日志）；记录与原始日志：`.work/dataforge/smoke-v1/records/mlp-seed-0/`（`record.json`、`stdout.log`、`stderr.log`）。`--smoke` 强制输出和记录都在 `.work/` 下，拒绝使用任何官方正式配置，拒绝覆盖已有产物。
- **预期输出与成功标志**：包装器打印一行 `mlp-seed-0: exit_code=0 wall_clock_seconds=<本次秒数> output=.work/dataforge/smoke-v1/output/mlp/seed-0-evaluation/0 record=.work/dataforge/smoke-v1/records/mlp-seed-0/record.json`，退出码 0；`record.json` 中 `profile=smoke`、`nonformal=true`、`exit_code=0`，输出目录出现 `DONE` 与 `report.json`。本机 `.work` 里已有的一次 1-epoch 冒烟记录为 `exit_code=0`、`wall_clock_seconds=3.645256`（只是那一次的观测，耗时不固定）。如果本地已有同名输出/记录，入口会以 `ERROR: refusing to overwrite an existing output or record: ...` 拒绝并退出 2；要再试一次，可另选都被 `.work` 包含的新目录，例如加 `--output-root .work\dataforge\smoke-try\output --records-root .work\dataforge\smoke-try\records`。
- 冒烟输出位于官方 `paper/` 目录之外，因此官方代码自带的 TabM head-selection 条件不会触发；示例使用本来就没有多头选择的普通 MLP。正式模式默认把输出放在 `paper/exp/` 下，保持官方行为。
- **下一步**：冒烟成功只说明入口、环境与数据可用；要验证正式六次，继续 §5.5。

### 5.5 正式复跑入口：在已有环境重新运行六次

**开始条件**：已有 `.venv` 与已准备的数据、可用 GPU；系统 Python 只需要启动包装器（numpy 仍随 CLI 导入）。本仓库在本机已有环境实际跑过六次，全部退出码 0；正式配置、种子与顺序均未改变。**会写什么**：只写被忽略的本地目录——官方输出到 `third_party/tabm/paper/exp/dataforge-repro-v1/<method>/seed-<n>-evaluation/0/`，包装器记录与日志到 `.work/dataforge/runs/repro-v1/<method>-seed-<n>/`；TabM 的官方 head-selection 兄弟目录也会生成在输出根下（忽略、辅助产物）。不自动改写 `results/formal/`，也不改 `results/analysis/`。

```powershell
foreach ($method in 'mlp', 'tabm') {
    foreach ($seed in 0, 1, 2) {
        python -m dataforge run --method $method --seed $seed
        if ($LASTEXITCODE -ne 0) { throw "run failed: $method seed $seed" }
    }
}
```

- 正式模式默认使用 `configs/<method>-seed-<n>.toml`，要求其 SHA-256 等于固定值，且 `n_epochs=-1`、方法/种子与配置一致；传入其他配置会被拒绝，非正式实验必须显式使用 `--smoke`。
- 启动前会重新执行来源检查，并核对顺序：`mlp-seed-0 → mlp-seed-1 → mlp-seed-2 → tabm-seed-0 → tabm-seed-1 → tabm-seed-2`。后一次要求同一记录根下前一次的 `record.json` 存在且 `exit_code==0`；不自动重试，不允许覆盖已有输出或记录。失败时应保留现场、先查明原因，再决定是否按原定配置与种子重跑。
- **预期输出与成功标志**：每次成功打印一行 `<key>: exit_code=0 wall_clock_seconds=<本次秒数> output=... record=...`；六次全为 `exit_code=0`，对应输出目录有 `DONE`、`report.json`、`summary.json`、`predictions.npz`，记录目录有 `record.json`、`stdout.log`、`stderr.log`。本次实际六行输出如下（墙钟每次都会变，仅作该次观测）：

  ```text
  mlp-seed-0: exit_code=0 wall_clock_seconds=8.973884 output=third_party/tabm/paper/exp/dataforge-repro-v1/mlp/seed-0-evaluation/0 record=.work/dataforge/runs/repro-v1/mlp-seed-0/record.json
  mlp-seed-1: exit_code=0 wall_clock_seconds=14.295483 output=third_party/tabm/paper/exp/dataforge-repro-v1/mlp/seed-1-evaluation/0 record=.work/dataforge/runs/repro-v1/mlp-seed-1/record.json
  mlp-seed-2: exit_code=0 wall_clock_seconds=10.005948 output=third_party/tabm/paper/exp/dataforge-repro-v1/mlp/seed-2-evaluation/0 record=.work/dataforge/runs/repro-v1/mlp-seed-2/record.json
  tabm-seed-0: exit_code=0 wall_clock_seconds=13.804168 output=third_party/tabm/paper/exp/dataforge-repro-v1/tabm/seed-0-evaluation/0 record=.work/dataforge/runs/repro-v1/tabm-seed-0/record.json
  tabm-seed-1: exit_code=0 wall_clock_seconds=15.650069 output=third_party/tabm/paper/exp/dataforge-repro-v1/tabm/seed-1-evaluation/0 record=.work/dataforge/runs/repro-v1/tabm-seed-1/record.json
  tabm-seed-2: exit_code=0 wall_clock_seconds=14.048385 output=third_party/tabm/paper/exp/dataforge-repro-v1/tabm/seed-2-evaluation/0 record=.work/dataforge/runs/repro-v1/tabm-seed-2/record.json
  ```

- 输出根可用 `--output-root` 修改，记录根可用 `--records-root` 修改，但正式模式的输出根必须留在 `third_party/tabm/paper/exp/` 下（保留官方项目目录行为和 TabM head-selection），记录根必须留在 `.work/` 下。默认的 `repro-v1` 路径若已存在，入口会拒绝覆盖；要再跑一次，请使用新的根目录（例如 `.work/dataforge/runs/repro-v2` 与 `third_party/tabm/paper/exp/dataforge-repro-v2`，输出根相对仓库路径），或者由你自行移走旧的被忽略目录后再按原命令运行。
- **下一步**：运行 §5.6 的 `verify-rerun` 核对新结果与归档是否一致；本次实际核验结果与逐种子数值见 [`results/repro/README.md`](results/repro/README.md)。

### 5.6 只读核验新复跑：verify-rerun

**开始条件**：已完成 §5.5（或已有同结构的六次复跑），系统 Python 与 numpy；不需要 `.venv`、GPU，也不训练。它读取的结果与归档完全分开：复跑记录默认读 `.work/dataforge/runs/repro-v1/`，复跑官方输出默认读 `third_party/tabm/paper/exp/dataforge-repro-v1/`，对照对象是 `results/formal/` 的六次正式归档。若本机有固定的 `Y_train/Y_val/Y_test.npy`，还会用它们按 `np.round` 独立重算复跑预测的准确率；没有标签时只跳过这一项并在报告里注明。**会写什么**：默认只读、不写任何文件；只有加 `--output` 才写出机器可读核验记录。

```powershell
# 只读：核验本机复跑并逐种子对照正式归档，不写文件
python -m dataforge verify-rerun

# 可选：把核验记录另存到本地工作区（示例，不覆盖已入库记录）
python -m dataforge verify-rerun --output .work\dataforge\rerun-check.json

# 若六次复跑用了自定义的根目录，把同样两个选项传进来（下面是假设的 repro-v2 示例）
python -m dataforge verify-rerun --output-root third_party\tabm\paper\exp\dataforge-repro-v2 --records-root .work\dataforge\runs\repro-v2
```

- **检查什么**：① 来源与固定配置：上游文件、配置、环境锁的来源哈希；`configs/<key>.toml` 的固定摘要、协议字段（`n_epochs=-1`、种子、batch、patience、AMP、优化器、数据设置、模型结构）以及 `report.config` 与配置一致。② 六次齐全与顺序：记录目录必须恰好是 `mlp-seed-0/1/2` 与 `tabm-seed-0/1/2`，每条记录的 `run_key`/方法/种子/`run_index`/顺序、`order_required_completed` 与退出码 0；记录的 `cwd`、解释器、命令、环境覆盖、输出路径、`model_py_sha256`、`upstream_commit` 也逐项核对。③ 关键产物齐全且内部一致：`report.json`、`summary.json`、`predictions.npz`、`DONE` 与两份日志存在；日志含官方起止横幅与数据缓存、AMP 标记且无 traceback；报告与摘要的 `scores`/`function`/`gpus`/`n_parameters` 等一致（记录的 GPU 名称须与既有环境 `NVIDIA GeForce RTX 4060 Laptop GPU` 一致，换设备不在已验证范围），各划分指标有限、support 正确；预测键、形状、dtype、范围正确，有标签时重算准确率与报告一致；记录中的 `post_exit_observation` 与实际日志大小/哈希一致，墙钟的记录值、`perf_counter` 区间和起止时间自洽。④ 逐种子对照归档：测试准确率（小数、百分点与差值）、实际参数量、除 `time` 外报告与摘要的全部顶层字段（含各划分全部指标），以及 train/val/test 预测数组逐位相等。
- **实际输出**：逐种子打印 `VALID <key> checks=50/50 comparison=identical`、准确率（小数与百分点）和参数量对照，最后一行是结论。本次实际核验的节选（六次同格式，完整数值见 [`results/repro/README.md`](results/repro/README.md)）：

  ```text
  Rerun verification: runs 6/6 valid; global checks 11/11
    VALID   mlp-seed-0 checks=50/50 comparison=identical
            test accuracy rerun=0.7932960893854749 (79.329609 pp) archived=0.7932960893854749 (79.329609 pp) diff=+0.000000 pp
            n_parameters rerun=193106 archived=193106 diff=0
    ...（其余五次同格式）
  RESULT: CONSISTENT (all six valid; compared values identical to results/formal)
  ```

- **成功是什么意思、退出码**：只有六次全部技术有效、且上述每个比较字段都**精确相等（不使用容差）**时才判定 `一致`（`consistent`），打印 `RESULT: CONSISTENT ...` 并退出 0。若六次技术有效但有字段与归档不同，判定 `有差异`（`different`），逐项列出 `differing_fields` 并退出 1——不会用容差掩盖，也不会挑种子或改归档去凑一致。若六次复跑记录/输出不齐、退出码非零、顺序或身份不符、配置/来源不符、报告与摘要/预测不一致等，则判定 `核验未通过`（`invalid`），列出失败检查项并退出 1。墙钟与官方 `report.time` 只作为观测信息，**不要求相等，也不参与判定**；端到端口径始终是包装器 `record.wall_clock_seconds`，不能用官方内部 timer 代替。
- **下一步**：结论 `一致` 时，可以直接读 [`results/repro/README.md`](results/repro/README.md) 与 [`results/repro/verification.json`](results/repro/verification.json)（本次实际核验的入库记录，由 `python -m dataforge verify-rerun --output results\repro\verification.json` 生成）；出现 `有差异` 或 `核验未通过` 时，看 `runs[*].checks_failed` 与 `runs[*].comparison.differing_fields` 定位。复跑记录只是已有环境的重跑复核，**不是原始正式证据，不用于改写定级**；正式结论仍看 `results/analysis/README.md`。

### 5.7 维护者：从原始现场重建证据归档（不是日常命令）

```powershell
# 仅在本地 .work 原始正式现场仍完整、且 results/formal 尚不存在时使用
python -m dataforge archive
```

该命令只读 `.work/formal` 与 `.work/upstream/.../paper/exp/dataforge-formal-v1`，把原始小产物按字节复制到新的 `results/formal/`，写出仓库相对路径的 manifest 与规范化计时记录。它会拒绝覆盖已有归档；新读者不需要运行它。

### 5.8 测试与代码检查

**开始条件**：系统已安装 `ruff` 与 `pytest`；不需要 `.venv`、网络或完整数据。测试临时目录位于被忽略的 `.work/dataforge/test-tmp/`。**会写什么**：只写测试临时目录，结束后清理；不改动证据包或归档。

```powershell
ruff check .
ruff format --check .
pytest -q
```

- **预期输出**：本机实测为 `All checks passed!`、`23 files already formatted`、`99 passed`（三者为退出码 0）；其中 `verify-rerun` 新增 21 个测试项。测试总数随代码增补可能变化，以 `pytest -q` 的最后一行与当前代码为准；若本地没有冻结标签，两项依赖标签的重算测试会自动跳过，其余照常运行。
- `pytest` 覆盖 `np.round` 的二分类口径（含精确 0.5）、配置/预测/计时等核验规则的负向用例、运行计划校验、数据安全提取、从仓库读取归档并得到六次全部通过（6/6）的集成检查，以及分析入口的定级分支与阈值边界、均值/样本标准差（n−1）/范围、百分点换算、六次全部纳入、分析产物字节级可重跑和“证据不足”负向用例。新增的 `verify-rerun` 测试用冻结归档构造临时复跑现场（不训练、不新增种子），覆盖正常六次一致、缺运行/缺记录、退出码非零、顺序元数据不符、配置/来源哈希不符、报告与摘要不一致、准确率或参数量与归档不一致、预测数组差异、缺关键产物等负向情形；本地固定标签存在时还会额外验证标签重算，否则这两项自动跳过。

## 6. 指标口径

- **主指标**：固定测试划分上的准确率，越大越好；也同时记录交叉熵、ROC-AUC 和混淆矩阵所需信息，但辅助值不替代准确率作为主指标。
- **发布口径**：每个方法报告三个种子的每次值、算术均值、样本标准差（分母 n−1）和范围；准确率可同时写小数和百分点。不得只报最好一次。**这些汇总值、图与定级只在 [`results/analysis/`](results/analysis/README.md) 中由 `python -m dataforge analyze` 从原始证据生成，不在根 README 手抄或手改。**
- **选择规则**：训练轮次只由验证集决定，官方代码在验证分数严格更高时更新最佳 step；测试集不参与调参或选模。正式配置 `n_epochs=-1`，早停 `patience=16`。
- **二分类概率重算**：官方 `paper/lib/metrics.py::_get_labels_and_probs` 对二分类概率使用 `labels = np.round(probs)`。NumPy 采用银行家舍入，保存的 float32 概率恰为 `0.5` 时标签为 0（类 0），不是类 1。对 [0,1] 内的概率，这等价于“类 1 当且仅当 p > 0.5”，但本项目实现直接调用 `np.round`，以保持边界语义和可测试性；不使用 `p >= 0.5` 的朴素规则。
- **已记录的边界事实**：`mlp-seed-2` 的 train 预测中有一个精确 0.5（索引 825，真实标签 0）。官方 `np.round` 口径下该样本判为类 0，与归档的 train 准确率一致；若用 `p >= 0.5` 会把它改判为类 1 并得到不同数值。归档 manifest 保存了该平局索引、标签和重算结果，供后续核对。
- **定级规则**：只用种子 0、1、2；`d_i = Acc_TabM(i) − Acc_MLP(i)`（百分点），`D` 为三个 `d_i` 的算术平均，`W` 为 TabM 准确率严格更高的种子数。支持 = `D ≥ 0.65` 个百分点且 `W ≥ 2`；部分支持 = `D > 0` 但不满足上条；不支持 = 证据有效且 `D ≤ 0`；证据不足 = 有效运行不齐、协议破坏或关键记录缺失。判定前 `D` 四舍五入到 9 位小数以避免二进制浮点边界误差。白话解释见 [`results/analysis/README.md`](results/analysis/README.md) 第 2 节：这是工程门槛，不是显著性检验。
- **效率口径**：每次运行的端到端墙钟由包装器的 `perf_counter` 给出（边界见第 2 节）；`analyze` 的耗时主口径只使用 `record.json` 的 `wall_clock_seconds`，逐次列出并以三次中位数之比给出倍数。官方 `report.time` 仅另名单列作旁证，不参与主口径耗时倍数或定级。若需报告纯训练阶段耗时，必须另起名称和边界。

## 7. 目录结构

```text
DataForge/
├── README.md                       本文件
├── THIRD_PARTY_NOTICES.md          上游代码、配置、数据来源与许可说明
├── pyproject.toml                  项目元数据、src 布局、Ruff、pytest
├── requirements.lock.txt           现有训练环境的 48 行版本记录（原样）
├── .gitattributes                  固定输入/原始证据禁用换行归一化
├── .gitignore                      排除 .work/.venv/_docs/数据/缓存/权重等
├── configs/
│   ├── mlp-seed-{0,1,2}.toml       六份官方正式配置的字节一致副本
│   ├── tabm-seed-{0,1,2}.toml
│   ├── smoke/mlp-seed-0-1epoch.toml  非正式冒烟配置（仅 n_epochs 改为 1）
│   └── PROVENANCE.json             配置来源、哈希、冒烟派生关系
├── docs/maintainers/
│   └── analysis-review.md          内部技术复核记录（历史快照，非入门材料）
├── third_party/tabm/
│   ├── LICENSE                     上游 Apache-2.0 原文
│   ├── PROVENANCE.json             固定提交子集文件清单与哈希
│   └── paper/
│       ├── pixi.toml               官方入口要求的 paper/ 目录标记原文
│       ├── bin/model.py            官方训练/评测入口（未修改）
│       └── lib/                    入口所需官方库（未修改）
├── src/dataforge/
│   ├── cli.py, runner.py, verify.py, rerun.py, analyze.py, archive.py, data.py
│   ├── constants.py, provenance.py, metrics.py, integrity.py, checks.py
│   └── __init__.py, __main__.py
├── tests/                          99 个单元/集成测试（无网络、不训练）
└── results/
    ├── formal/                     原始六次正式运行的证据（只读，不被分析或复跑改写）
    │   ├── README.md               归档边界、排除项、核验方法、预期结果与下一步
    │   ├── manifest.json           六次运行文件哈希、计时、重算与核验记录
    │   ├── verification.json       仓库只读核验记录（archive-only）
    │   └── runs/<method>-seed-<n>/
    │       ├── report.json, summary.json, predictions.npz
    │       ├── stdout.log, stderr.log  原样副本
    │       └── record.json         仓库相对路径的计时/命令记录
    ├── analysis/                   由 `python -m dataforge analyze` 生成的证据包
    │   ├── README.md               结果说明、重跑方法、口径、结论摘要与适用边界
    │   ├── summary.json            逐次/逐方法统计、差值 D/W、定级、效率与原文参考
    │   ├── summary_runs.csv        六次逐次明细（准确率小数/百分点、参数量、墙钟）
    │   ├── summary_methods.csv     逐方法均值、样本标准差、范围、耗时中位数
    │   ├── seed_differences.csv    逐种子准确率差 d_i（百分点）
    │   ├── confusion_matrices.csv  逐种子测试混淆矩阵（np.round 重算）
    │   ├── accuracy_by_seed.png    测试准确率逐种子与三种子均值对比图
    │   └── cost_comparison.png     参数量与端到端墙钟逐次值/中位数代价图
    └── repro/                      已有环境复跑复核（不是原始正式证据）
        ├── README.md               本次复跑摘要、逐种子对照与复查方法
        └── verification.json       实际复跑的只读核验记录（逐种子比较、计时观测、结论）
```

本地运行期目录都不入库：`.work/`（原始正式现场与下载、复跑记录 `.work/dataforge/runs/repro-v1/`、冒烟输出、测试临时目录）、`.venv/`、`third_party/tabm/paper/{data,cache,exp}/`、`_docs/`（本地私有文档目录）。完整数据包、checkpoint 权重、TensorBoard events、缓存、完整官方训练日志和虚拟环境永不进入 Git；`results/repro/` 只保存小型摘要与核验 JSON。

## 8. 已知限制与未验证范围

1. **可复跑范围有限**：已验证的是本机已有 `.venv` 与已有固定数据下六次正式配置的重跑和核验（结果见 `results/repro/`）。全新机器上的从零安装、依赖重建、其他 GPU/驱动/系统均未验证，不在仓库已验证范围内；仓库不含 `.venv`，不提供安装教程。
2. **归档只携带小产物**：`results/formal/` 每次保存 `report.json`、`summary.json`、`predictions.npz`、stdout/stderr 原样副本，以及相对路径记录。`checkpoint.pt`、`DONE`、TensorBoard events、数据、缓存和 `.venv` 不在 Git 中；原始现场继续留在本地 `.work`。因此默认 `verify` 不会重新读取 checkpoint 来重算训练日志/早停状态；它核对 manifest 中记录的现场核验状态、被排除产物的哈希，以及训练事实之间的内部一致性。复跑的本地产出目录里确有完整官方文件，但同样不入库。
3. **默认归档核验不含真实标签重算**：`Y_*.npy` 不提交。需要逐样本重算准确率时先准备数据并使用 `verify --labels-dir`；不提供数据时仍会检查预测数组、精确 0.5 的索引以及 manifest 中记录的重算结果与报告一致。`verify-rerun` 同样把本地标签重算作为可选加强项。
4. **TabM 官方 head-selection 是辅助产物**：`seed-*-best-head-evaluation` 与 `seed-*-greedy-heads-evaluation` 目录不进入 `results/formal/`，manifest 的 `auxiliary` 仅登记其相对位置、heads 和耗时，不归档、不纳入主结果，也不做分析；复跑时它们在本地输出根下自动生成，同样不纳入主结果。普通单头 MLP 按官方条件不产生这些目录。
5. **上游只纳入固定提交的最小可运行子集**（9 个文件，见 `third_party/tabm/PROVENANCE.json`），不是完整上游仓库；没有上游历史 `exp`、其他实验、Notebook、工具脚本、数据或锁文件副本。`pixi.toml` 只作为官方入口的目录断言标记原样保留，本项目不执行 Pixi。
6. **环境偏差存在，锁文件不是安装脚本**：现有训练环境是 Windows + Python 3.12.4 + torch 2.2.0+cu118；上游 Pixi 声明不同。`requirements.lock.txt` 是现有环境的版本记录，不是全新安装验证过的脚本。
7. **项目原创代码许可尚未定稿**：根目录刻意没有 `LICENSE`，见下一节。
8. **分析结论只覆盖本缩小实验**：`results/analysis/` 的定级只用种子 0、1、2 的三次配对结果，只限本固定划分、本配置、本机条件；不做显著性检验，不用辅助指标改级，不把结果扩大为对论文其他数据集或全部效率主张的判断。两套原文参考（论文附录 Table 19 与作者同划分 15 种子旧报告）单列且不是本机结果，不混算。本地 Wine 标签不入 Git；没有标签时 `analyze` 仍可只用归档记录生成准确率、效率与定级证据包，但逐种子测试混淆矩阵留空，产物与已提交完整版不同。
9. **复跑记录不是原始正式证据**：`results/repro/` 只说明这次在已有环境的复跑与归档一致（以及计时观测），不替换原六次归档，不用于改写等级。每次重跑的墙钟甚至末位数值都可能不同；核验按精确相等判定并如实列出差异，不做事后挑选或容差修饰。

## 9. 第三方代码、数据与许可

- **TabM 代码、官方配置**：来源于 <https://github.com/yandex-research/tabm> 的固定提交 `b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c`，Apache-2.0。`third_party/tabm/` 下 9 个文件与上游逐字节一致、未修改；完整上游许可证原文见 [`third_party/tabm/LICENSE`](third_party/tabm/LICENSE)。`configs/*.toml` 的六份正式配置是该提交官方文件的字节一致副本；冒烟配置是项目另存的非正式派生文件。DataForge 不是 TabM 的作者，也不把上游代码或配置说成原创。
- **数据**：TabM 官方 `data.tar`（<https://huggingface.co/datasets/rototoHF/tabm-data>）；Wine 原始来源为 UCI Wine Quality（CC BY 4.0），本数据是 Grinsztajn 等人的转换版（OpenML 44091 v8），不是本项目自制。数据不入 Git，使用时保留来源署名。
- **依赖**：训练依赖及其版本见 `requirements.lock.txt`；各第三方包适用其各自许可证，这里不重新授权。
- **项目原创代码**：`src/dataforge/`、`tests/` 及项目自有文档的许可证**尚未选择**，留待项目负责人定稿；目前不创建根 `LICENSE`，也不以任何方式声称原创部分已采用某个许可证。这一待定不影响 `third_party/` 下 Apache-2.0 代码和上游数据的既有许可。

更完整的来源、纳入清单、未修改声明和数据署名见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)；配置和上游子集的逐文件哈希见各自的 `PROVENANCE.json`。
