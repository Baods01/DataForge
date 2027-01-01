# DataForge

**一句话简介：** DataForge 是一个最小可复跑的表格二分类对比工程底座：用固定的 TabM 官方代码、官方 Wine 数据和六份官方配置，留下六次正式运行的原始小产物，并提供只读核验、固定入口运行命令，以及从原始证据只读生成汇总、对比图、效率代价分析与定级证据包的分析入口。

> 本仓库是工程与证据底座，不是课程报告。六次运行的原始记录见 [`results/formal/`](results/formal/README.md)，只用于只读核对；汇总表、对比图、效率代价分析、两套原文对照与按冻结口径得到的定级结果由 `python -m dataforge analyze` 只读消费这些原始记录后写在 [`results/analysis/`](results/analysis/README.md)。分析不训练、不新增种子、不改原始证据，结论只限本固定划分、本配置、本机条件与种子 0/1/2；数值、定级与适用边界以分析证据包为准。

## 1. 问题与范围

项目在一个固定划分上做受控的小范围检验：官方预处理 Wine 二分类数据（11 个数值特征，训练/验证/测试为 1787/230/537 条）上，比较官方调参普通 MLP 与普通 TabM，在固定种子 0、1、2 下各运行一次，并保存参数量与端到端墙钟耗时，供后续分析。

| 项目 | 固定口径 |
|---|---|
| 论文 | Gorishniy, Kotelnikov, Babenko. *TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling*. ICLR 2025 |
| 官方代码 | <https://github.com/yandex-research/tabm>，Apache-2.0，提交 `b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c` |
| 入口 | 未修改的官方 `paper/bin/model.py`；训练、验证、早停和指标均由官方代码执行 |
| 主方法 | `configs/tabm-seed-{0,1,2}.toml`：普通 TabM，`k=32`、4 个块、块宽 480、dropout 0 |
| 唯一基线 | `configs/mlp-seed-{0,1,2}.toml`：普通 MLP，2 个块、块宽 432、dropout 0 |
| 数据 | 官方 `data.tar` 中唯一的 `classif-num-medium-0-wine`，不混入其他数据集或 Wine 划分 |
| 正式运行数 | 2 种方法 × 3 个种子 = 6 次，顺序固定为 mlp 0/1/2 → tabm 0/1/2 |
| 共同训练设置 | 官方配置原样：batch 32、AdamW、patience 16、`n_epochs=-1`、梯度裁剪 1.0、AMP；仅用验证集早停和选最佳轮次 |

范围之外：第二个基线、第二个数据集、额外种子、调参搜索、额外消融、最终课程报告正文或 PPT。正式结果的汇总表、图与定级只在 `results/analysis/` 的证据包中生成，不写成课程报告。

## 2. 方法与架构

官方 `paper/bin/model.py` 读取一份 TOML 配置，在 `paper/`（固定上游子集位于 `third_party/tabm/paper/`）下工作，完成数据加载、训练、验证早停、checkpoint 重载、最终评测和结果写出。本项目**不修改、不插桩**这些上游文件；项目自有代码在 `src/dataforge/`，只做五类事情：

1. **准备数据**（`prepare-data`）：校验 `data.tar` 的 SHA-256，仅安全提取 `classif-num-medium-0-wine` 的 8 个文件并逐个核对哈希。
2. **正式运行包装**（`run`）：先核对固定上游文件、配置和环境锁的来源哈希，再以 `third_party/tabm/paper/` 为工作目录启动官方入口；原样保存 stdout/stderr、退出码、命令和计时记录。正式模式只接受六份冻结配置的字节一致副本，并强制顺序、拒绝覆盖已有产物、不自动重试。
3. **只读核验**（`verify`）：从仓库读取 `results/formal/`，核对归档文件哈希、配置与报告、summary 与报告、预测数组、计时、日志横幅、核验记录和预测重算口径。默认只用仓库内容与开发环境的 numpy；提供 `--labels-dir` 时再独立用真实标签重算准确率。
4. **来源检查**（`check-provenance`）：核对 `third_party/tabm/`、`configs/`、`requirements.lock.txt` 的冻结哈希。
5. **只读结果分析**（`analyze`）：以 `results/formal/` 的六次原始证据为唯一本机结果来源，生成 `results/analysis/` 下的 `summary.json`、汇总 CSV、准确率与代价对比图、逐种子测试混淆矩阵、两套原文参考与冻结口径下的定级说明。它先调用既有只读核验判断证据是否有效，不训练、不重跑、不改原始证据，也不写课程报告。

```text
configs/*.toml ──┐
third_party/tabm/paper/{bin/model.py, lib/*.py, pixi.toml} ──┤ 官方代码原样执行
third_party/tabm/paper/data/classif-num-medium-0-wine (忽略) ─┘
                                  │
                    dataforge.run（薄包装、计时、原始日志）
                                  │
            results/formal/ ← 六次正式运行的原始小产物（本次归档）
                                  │
                    dataforge.verify（只读）
                                  │
                    dataforge.analyze（只读）──→ results/analysis/
```

计时口径：包装器用 `time.perf_counter()`，从调用 `Popen` 前一刻开始，到 `wait()` 返回后一刻结束；覆盖解释器启动、导入、数据加载、完整训练、每轮验证、早停、最佳 checkpoint 重载、收尾评测、TabM 官方 head-selection（若执行）和写出完成标记。不含安装、下载、人工操作、配置快照或事后核验。官方 `report.time` 是入口内部 timer，只作旁证，不是端到端墙钟。

## 3. 环境要求与安装

### 3.1 锁定训练环境（`.venv`，未入库）

- 正式运行使用的解释器是仓库根下被忽略的 `.venv`（Python 3.12.4，Windows 11，NVIDIA GeForce RTX 4060 Laptop GPU 8 GB）。
- 已批准环境锁是 [`requirements.lock.txt`](requirements.lock.txt)：`pip freeze --all` 的 48 行原样副本（含 `pip`、`setuptools`），原始字节 SHA-256 为 `69024649…c29c`，按 LF 归一化后 SHA-256 为 `da1ea76d…f78a`。`pip check` 的结果为 `No broken requirements found.`。
- 关键版本包括 `torch==2.2.0+cu118`（CUDA build 11.8）、`numpy==1.26.3`、`scikit-learn==1.3.2`、`scipy==1.11.3`、`tensorboard==2.15.2`、`delu==0.0.25`、`rtdl_num_embeddings==0.0.11`、`rtdl_revisiting_models==0.0.2`。完整清单只看锁文件。
- 上游 `paper/pixi.toml` 描述的是 Linux 上的 Pixi 环境（Python 3.10.12、torch 2.0.1 等），与本机 Windows Python 3.12.4 + torch 2.2.0+cu118 并不逐项相同。已批准的六次正式运行是在本机环境中完成的，环境差异已在原始现场证据中记录；本仓库不把两者说成同一个环境。

**新机重建说明（本轮未执行，也不是本轮授权范围）。** 本仓库不包含 `.venv`，本轮没有安装、升级或降级任何依赖，也没有验证过全新安装。理论上需要：64 位 Python 3.12.4、可用的 NVIDIA 驱动与 CUDA 11.8 轮子支持；在仓库根创建 `.venv`；按 `requirements.lock.txt` 的精确版本安装（其中 `torch==2.2.0+cu118` 需要 PyTorch 的 cu118 轮子索引，其余固定版本来自 PyPI）；最后确认 `pip check` 无冲突且 `pip freeze --all` 与锁文件一致。任何环境偏差都应重新记录，不应静默视为同一环境。

**不要把 ruff、pytest 等开发工具装进 `.venv`。** 本仓库的开发与核验命令使用系统已有工具。

### 3.2 开发与核验工具

- 需要 Python ≥ 3.11（本机系统 Python 为 3.12.4）、numpy 与 matplotlib（本机系统已有；matplotlib 仅用于 `analyze` 生成图）、`pytest` 和 `ruff`（本机系统已有）。本项目没有要求联网安装；分析也不改动训练环境的 `requirements.lock.txt`。
- `src` 布局不要求安装包。文档中的命令都在仓库根执行，先设置一次：

```powershell
$env:PYTHONPATH = "src"
```

- `pytest` 已通过 `pyproject.toml` 设置源码路径；Ruff 只检查项目自有代码与测试，`third_party/`、`results/`、`configs/` 等不参与格式化。

## 4. 数据获取与校验

- 官方数据入口：[`rototoHF/tabm-data`](https://huggingface.co/datasets/rototoHF/tabm-data) 数据集页的 `data.tar`。把下载文件放在被忽略的 `.work/downloads/data.tar`（也可放其他位置，用 `--archive` 指定）。
- 冻结身份：`data.tar` 为 1,034,147,840 字节，SHA-256 `d8038250c20a83f241bab822c32b71c622c032b8c25559e9ab26caeafca5385d`。这是本地留痕值，未见上游公布的公开校验值可对照。
- 只提取 `classif-num-medium-0-wine` 的 8 个文件（`info.json`、`READY`、`X_num_{train,val,test}.npy`、`Y_{train,val,test}.npy`）到 `third_party/tabm/paper/data/classif-num-medium-0-wine/`；数据目录被 `.gitignore` 排除，永不提交。完整压缩包不整包解压。
- 提取命令（会先核对整包 SHA-256；已有目标且哈希不符时拒绝覆盖，已有目标且全部匹配时只做校验）：

```powershell
python -m dataforge prepare-data --archive .work\downloads\data.tar
```

- 校验通过的固定事实：训练 1787 条（标签 0/1 为 896/891）、验证 230 条（109/121）、测试 537 条（272/265），共 2554 条、11 个数值特征。`info.json` 标为 `binclass`。逐文件 SHA-256 记录在 [`results/formal/manifest.json`](results/formal/manifest.json) 的 `frozen.dataset.files` 与 `src/dataforge/constants.py`。
- 来源与许可：原始数据为 UCI Wine Quality（CC BY 4.0）；本数据是 Grinsztajn 等人的表格基准转换版（OpenML 数据集 44091，版本 8）；实际取数使用 TabM 官方 `data.tar` 分发包。DataForge 不自制、不拥有该数据，也不另行授权；详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

## 5. 命令

以下都在仓库根执行，并假定已设置 `$env:PYTHONPATH = "src"`。`python` 指系统 Python；`run` 默认启动 `.venv\Scripts\python.exe`。

### 5.1 固定输入自检

```powershell
python -m dataforge check-provenance
```

核对 9 个固定上游文件、6 份正式配置、1 份非正式冒烟配置、`requirements.lock.txt` 的字节哈希和来源映射，不启动训练，不写文件。

### 5.2 只读核验六次正式归档

```powershell
# 只用仓库内归档与配置（不要求数据或 .venv）
python -m dataforge verify

# 另用本地数据标签独立重算准确率（需先执行第 4 节的数据准备）
python -m dataforge verify --labels-dir third_party\tabm\paper\data\classif-num-medium-0-wine

# 只核验一次，或保存机器可读核验记录
python -m dataforge verify --run tabm-seed-1
python -m dataforge verify --output results\formal\verification.json
```

- 默认（archive-only）逐个读取 6 次归档，核对归档文件哈希、配置与 `report.config`、summary 与报告、指标有限性和 support、预测形状/dtype/范围、日志与计时记录、训练事实的内部一致性、被记录的 `np.round` 重算结果以及精确 0.5 平局索引。它不需要 Wine 原始数据。
- `--labels-dir` 读取 `Y_train.npy`、`Y_val.npy`、`Y_test.npy`，按官方 `np.round` 口径独立重算每个 split 的准确率，并与 `report.json` 和归档核验记录对照。
- 正常时输出 `RESULT: PASS (all six valid)`，退出码 0；任一检查失败则输出失败项并返回 1。`--output` 写出的归档核验记录是确定性的、含仓库相对路径的 JSON。

### 5.3 只读结果分析（汇总、图、效率代价与定级）

```powershell
# 只读 results/formal 的六次正式原始证据，生成或重写 results/analysis/ 证据包
python -m dataforge analyze

# 可选：显式指定冻结标签目录（默认自动使用本地已准备好的标签）或输出目录
python -m dataforge analyze --labels-dir third_party\tabm\paper\data\classif-num-medium-0-wine --output-dir results\analysis
```

- 该入口先调用只读核验判断证据是否有效（本地冻结标签可用时为 `archive+labels`，否则为 `archive-only`），再统计测试准确率（逐次值、算术均值、样本标准差 n−1、范围，同时给小数与百分点）、逐种子差值 `d_i` 与 `D`/`W`、实际参数量与 `record.json` 的端到端墙钟（逐次值与三次中位数），按冻结规则给出等级，并把两套原文参考单列。官方 `report.time` 只另名作旁证，不参与主口径耗时倍数或定级。
- 产物：`results/analysis/summary.json`、`summary_runs.csv`、`summary_methods.csv`、`seed_differences.csv`、`confusion_matrices.csv`、`accuracy_by_seed.png`、`cost_comparison.png` 与由脚本生成的 `README.md`。逐种子测试混淆矩阵只在本地冻结标签可用时计算，仅作透明性说明，不新增验收线；无标签时该列留空并在 `summary.json` 中注明。
- 脚本不训练、不重跑、不新增种子，不写入 `results/formal/`；它拒绝把输出目录设为仓库根、`results/formal` 或其祖先目录。证据有效时退出码 0，定级为“证据不足”时退出码 1，但仍会写出证据包。同一输入与环境下重复运行得到字节一致的产物。
- 分析结论只限本固定划分、本配置、本机条件与种子 0、1、2；不做显著性检验，不把局部结果扩大为对论文全部主张的判断。完整口径、数值与边界见 [`results/analysis/README.md`](results/analysis/README.md)。

### 5.4 非正式 1-epoch 冒烟

```powershell
python -m dataforge run --method mlp --seed 0 --smoke --config configs/smoke/mlp-seed-0-1epoch.toml
```

- 该命令用仓库中的薄包装调用固定上游入口；冒烟配置是官方 `configs/mlp-seed-0.toml` 的副本，**只把 `n_epochs` 从 -1 改为 1**，其余字段不变（来源见 [`configs/PROVENANCE.json`](configs/PROVENANCE.json)）。它只用于验证入口可运行，不是正式协议，不进入 `results/formal/`。
- 默认输出：`.work/dataforge/smoke-v1/output/<method>/seed-<n>-evaluation/0/`；记录与原始日志：`.work/dataforge/smoke-v1/records/<method>-seed-<n>/`。`--smoke` 强制输出和记录都在被忽略的 `.work/` 下，拒绝使用任何官方正式配置，拒绝覆盖已有产物。
- 冒烟输出位于官方 `paper/` 目录之外，因此官方代码自带的 TabM head-selection 条件不会触发；示例使用本来就没有多头选择的普通 MLP。正式模式默认把输出放在 `paper/exp/` 下，保持官方行为。
- 冒烟会按官方 `data.cache=true` 在 `third_party/tabm/paper/cache/` 生成本地缓存（被忽略，不入库）。

### 5.5 正式复跑入口（本轮未重跑六次）

```powershell
foreach ($method in 'mlp', 'tabm') {
    foreach ($seed in 0, 1, 2) {
        python -m dataforge run --method $method --seed $seed
        if ($LASTEXITCODE -ne 0) { throw "run failed: $method seed $seed" }
    }
}
```

- 正式模式默认使用 `configs/<method>-seed-<n>.toml`，要求其 SHA-256 等于冻结值，且 `n_epochs=-1`、方法/种子与配置一致；传入其他配置会被拒绝，非正式实验必须显式使用 `--smoke`。
- 默认输出到 `third_party/tabm/paper/exp/dataforge-repro-v1/<method>/seed-<n>-evaluation/0/`（被 `.gitignore` 排除），记录写到 `.work/dataforge/runs/repro-v1/<method>-seed-<n>/`（被忽略）。输出根可用 `--output-root` 修改，但正式模式必须留在 `third_party/tabm/paper/exp/` 下，以保留官方的项目目录行为和 TabM head-selection。记录根可用 `--records-root` 修改，但必须留在 `.work/` 下。
- 启动前会重新执行来源检查，并核对顺序：`mlp-seed-0 → mlp-seed-1 → mlp-seed-2 → tabm-seed-0 → tabm-seed-1 → tabm-seed-2`。后一次要求同一记录根下前一次的 `record.json` 存在且 `exit_code==0`；不自动重试，不允许覆盖已有输出或记录。失败时应保留现场、先查明原因，再决定是否按原定配置与种子重跑。
- 这条入口只启动官方入口并保存日志/计时记录；它不会自动改写或覆盖 `results/formal/`。

### 5.6 维护者：从原始现场重建证据归档

```powershell
# 仅在本地 .work 原始正式现场仍完整、且 results/formal 尚不存在时使用
python -m dataforge archive
```

该命令只读 `.work/formal` 与 `.work/upstream/.../paper/exp/dataforge-formal-v1`，把原始小产物按字节复制到新的 `results/formal/`，写出仓库相对路径的 manifest 与规范化计时记录。它会拒绝覆盖已有归档；不是日常复跑命令。

### 5.7 测试与代码检查

```powershell
ruff check .
ruff format --check .
pytest -q
```

`pytest` 覆盖 `np.round` 的二分类口径（含精确 0.5）、配置/预测/计时等核验规则的负向用例、运行计划校验、数据安全提取、从仓库读取归档并得到六次全部通过（6/6）的集成检查，以及分析入口的定级分支与阈值边界、均值/样本标准差（n−1）/范围、百分点换算、六次全部纳入、分析产物字节级可重跑和“证据不足”负向用例。测试使用 `.work/dataforge/test-tmp/` 内的临时目录，不访问网络，不需要 `.venv` 或完整数据。

## 6. 指标口径

- **主指标**：冻结测试划分上的准确率，越大越好；也同时记录交叉熵、ROC-AUC 和混淆矩阵所需信息，但辅助值不替代准确率作为主指标。
- **发布口径**：每个方法报告三个种子的每次值、算术均值、样本标准差（分母 n−1）和范围；准确率可同时写小数和百分点。不得只报最好一次。**这些汇总值、图与定级只在 [`results/analysis/`](results/analysis/README.md) 中由 `python -m dataforge analyze` 从原始证据生成，不在根 README 手抄或手改。**
- **选择规则**：训练轮次只由验证集决定，官方代码在验证分数严格更高时更新最佳 step；测试集不参与调参或选模。正式配置 `n_epochs=-1`，早停 `patience=16`。
- **二分类概率重算**：官方 `paper/lib/metrics.py::_get_labels_and_probs` 对二分类概率使用 `labels = np.round(probs)`。NumPy 采用银行家舍入，保存的 float32 概率恰为 `0.5` 时标签为 0（类 0），不是类 1。对 [0,1] 内的概率，这等价于“类 1 当且仅当 p > 0.5”，但本项目实现直接调用 `np.round`，以保持边界语义和可测试性；不使用 `p >= 0.5` 的朴素规则。
- **已记录的边界事实**：`mlp-seed-2` 的 train 预测中有一个精确 0.5（索引 825，真实标签 0）。官方 `np.round` 口径下该样本判为类 0，与归档的 train 准确率一致；若用 `p >= 0.5` 会把它改判为类 1 并得到不同数值。归档 manifest 保存了该平局索引、标签和重算结果，供后续核对。
- **效率口径**：每次正式运行的端到端墙钟由包装器的 `perf_counter` 给出（边界见第 2 节）；`analyze` 的耗时主口径只使用 `record.json` 的 `wall_clock_seconds`，逐次列出并以三次中位数之比给出倍数。官方 `report.time` 仅另名单列作旁证，不参与主口径耗时倍数或定级。若需报告纯训练阶段耗时，必须另起名称和边界。

## 7. 目录结构

```text
DataForge/
├── README.md                       本文件
├── THIRD_PARTY_NOTICES.md          上游代码、配置、数据来源与许可说明
├── pyproject.toml                  项目元数据、src 布局、Ruff、pytest
├── requirements.lock.txt           已批准训练环境的 48 行冻结清单（原样）
├── .gitattributes                  冻结输入/原始证据禁用换行归一化
├── .gitignore                      排除 .work/.venv/_docs/数据/缓存/权重等
├── configs/
│   ├── mlp-seed-{0,1,2}.toml       六份官方正式配置的字节一致副本
│   ├── tabm-seed-{0,1,2}.toml
│   ├── smoke/mlp-seed-0-1epoch.toml  非正式冒烟配置（仅 n_epochs 改为 1）
│   └── PROVENANCE.json             配置来源、哈希、冒烟派生关系
├── third_party/tabm/
│   ├── LICENSE                     上游 Apache-2.0 原文
│   ├── PROVENANCE.json             固定提交子集文件清单与哈希
│   └── paper/
│       ├── pixi.toml               官方入口要求的 paper/ 目录标记原文
│       ├── bin/model.py            官方训练/评测入口（未修改）
│       └── lib/                    入口所需官方库（未修改）
├── src/dataforge/
│   ├── cli.py, runner.py, verify.py, analyze.py, archive.py, data.py
│   ├── constants.py, provenance.py, metrics.py, integrity.py, checks.py
│   └── __init__.py, __main__.py
├── tests/                          78 个单元/集成测试（无网络、无大数据）
├── results/formal/                 六次正式运行的原始证据（只读，不被分析改写）
│   ├── README.md                   归档边界、排除项与核验方法
│   ├── manifest.json               六次运行文件哈希、计时、重算与核验记录
│   ├── verification.json           仓库只读核验记录（archive-only）
│   └── runs/<method>-seed-<n>/
│       ├── report.json, summary.json, predictions.npz
│       ├── stdout.log, stderr.log  原样副本
│       └── record.json             仓库相对路径的计时/命令记录
└── results/analysis/               由 `python -m dataforge analyze` 生成的证据包
    ├── README.md                   重跑方法、口径、输出清单、结论摘要与适用边界
    ├── summary.json                逐次/逐方法统计、差值 D/W、定级、效率与原文参考
    ├── summary_runs.csv            六次逐次明细（准确率小数/百分点、参数量、墙钟）
    ├── summary_methods.csv         逐方法均值、样本标准差、范围、耗时中位数
    ├── seed_differences.csv        逐种子准确率差 d_i（百分点）
    ├── confusion_matrices.csv      逐种子测试混淆矩阵（np.round 重算）
    ├── accuracy_by_seed.png        测试准确率逐种子与三种子均值对比图
    └── cost_comparison.png         参数量与端到端墙钟逐次值/中位数代价图
```

本地运行期目录都不入库：`.work/`（原始完整现场、记录与冒烟）、`.venv/`、`third_party/tabm/paper/{data,cache,exp}/`、`_docs/`（私有文档仓库）。完整数据包、checkpoint 权重、TensorBoard events、缓存和虚拟环境永不进入 Git。

## 8. 团队分工与贡献

- **用户**：确定题目、冻结验收口径、批准环境与许可事项；最终决定项目原创代码的许可证。
- **总管 Agent**：任务拆分、范围与口径把关、验收和提交决定。
- **前序工作阶段（环境与实验）**：在 `.work` 中创建隔离环境、完成最小冒烟与六次正式运行，并逐次只读核验；原始现场和更详细的内部证据留在 `.work`，不在本仓库中。
- **工程实现 Agent（repo-builder）**：整理本仓库——固定上游子集、配置与来源清单，编写项目自有 CLI、核验逻辑与测试，归档六次原始小产物，完成冒烟复跑与质量检查。
- **结果分析阶段（result-analyst）**：只读 `results/formal/`，实现并测试 `analyze` 入口，生成 `results/analysis/` 的汇总表、对比图、效率代价分析、原文对照与冻结口径下的定级证据包；未训练、未新增种子、未改动原始证据，也未写课程报告正文、PDF 或 PPT。
- 本仓库不含个人姓名、学号、账号、密钥或本机绝对路径；第三方代码、配置与数据的贡献归其原作者，见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

## 9. 已知限制

1. **本轮没有重跑六次正式训练**，也没有重建或改动 `.venv`。归档的原始产物来自前序正式运行；本轮只验证了仓库入口的一次非正式 1-epoch MLP 冒烟（退出码 0）。
2. **归档只携带小产物**：每次的 `report.json`、`summary.json`、`predictions.npz`、stdout/stderr 原样副本，以及相对路径记录。`checkpoint.pt`、`DONE`、TensorBoard events、数据、缓存和 `.venv` 不在 Git 中；原现场继续留在 `.work`。因此默认 `verify` 不会重新读取 checkpoint 来重算训练日志/早停状态；它核对归档 manifest 中记录的现场核验状态、被排除产物的哈希，以及训练事实之间的内部一致性。
3. **默认核验不含真实标签重算**：`Y_*.npy` 不提交。需要逐样本重算准确率时先准备数据并使用 `--labels-dir`；不提供数据时仍会检查预测数组、精确 0.5 的索引以及 manifest 中记录的重算结果与报告一致。
4. **TabM 官方 head-selection 是辅助产物**：`seed-*-best-head-evaluation` 与 `seed-*-greedy-heads-evaluation` 目录只保留在原 `.work` 现场，manifest 的 `auxiliary` 仅登记其相对位置、heads 和耗时，不归档、不纳入主结果，也不做分析。普通单头 MLP 按官方条件不产生这些目录。
5. **上游只纳入固定提交的最小可运行子集**（9 个文件，见 `third_party/tabm/PROVENANCE.json`），不是完整上游仓库；没有上游历史 `exp`、其他实验、Notebook、工具脚本、数据或锁文件副本。`pixi.toml` 只作为官方入口的目录断言标记原样保留，本项目不执行 Pixi。
6. **环境偏差与新机重建未验证**：正式环境是 Windows + Python 3.12.4 + torch 2.2.0+cu118；上游 Pixi 声明不同。`requirements.lock.txt` 是已批准环境的冻结快照，不是本轮验证过的全新安装脚本。
7. **项目原创代码许可尚未定稿**：根目录刻意没有 `LICENSE`，见下一节。
8. **分析结论只覆盖本缩小实验**：`results/analysis/` 的定级只用种子 0、1、2 的三次配对结果，只限本固定划分、本配置、本机条件；不做显著性检验，不用辅助指标改级，不把结果扩大为对论文其他数据集或全部效率主张的判断。两套原文参考（论文附录 Table 19 与作者同划分 15 种子旧报告）单列且不是本机结果，不混算。本地 Wine 标签不入 Git；没有标签时 `analyze` 仍可只用归档记录生成准确率、效率与定级证据包，但逐种子测试混淆矩阵留空。

## 10. 第三方代码、数据与许可

- **TabM 代码、官方配置**：来源于 <https://github.com/yandex-research/tabm> 的固定提交 `b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c`，Apache-2.0。`third_party/tabm/` 下 9 个文件与上游逐字节一致、未修改；完整上游许可证原文见 [`third_party/tabm/LICENSE`](third_party/tabm/LICENSE)。`configs/*.toml` 的六份正式配置是该提交官方文件的字节一致副本；冒烟配置是项目另存的非正式派生文件。DataForge 不是 TabM 的作者，也不把上游代码或配置说成原创。
- **数据**：TabM 官方 `data.tar`（<https://huggingface.co/datasets/rototoHF/tabm-data>）；Wine 原始来源为 UCI Wine Quality（CC BY 4.0），本数据是 Grinsztajn 等人的转换版（OpenML 44091 v8），不是本项目自制。数据不入 Git，使用时保留来源署名。
- **依赖**：训练依赖及其版本见 `requirements.lock.txt`；各第三方包适用其各自许可证，这里不重新授权。
- **项目原创代码**：`src/dataforge/`、`tests/` 及项目自有文档的许可证**尚未选择**，留待用户定稿前拍板；本轮不创建根 `LICENSE`，也不以任何方式声称原创部分已采用某个许可证。这一待定不影响 `third_party/` 下 Apache-2.0 代码和上游数据的既有许可。

更完整的来源、纳入清单、未修改声明和数据署名见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)；配置和上游子集的逐文件哈希见各自的 `PROVENANCE.json`。
