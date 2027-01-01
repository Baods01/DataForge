# 第三方来源与许可说明

本文件说明 DataForge 仓库中来自上游的代码、配置和数据的来源、许可与归属。它不是项目原创部分的许可证：项目原创部分采用 MIT（见根目录 [`LICENSE`](LICENSE)），该许可不覆盖本文件列出的上游代码、官方配置、第三方依赖和数据；它们各自沿用原有许可与署名（见文末第 4 节）。

## 1. TabM 官方代码（未修改的固定子集）

- **作品**：*TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling*（ICLR 2025），作者 Gorishniy、Kotelnikov、Babenko。
- **上游仓库**：<https://github.com/yandex-research/tabm>
- **固定提交**：`b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c`
- **固定源码归档**：<https://codeload.github.com/yandex-research/tabm/tar.gz/b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c>，9,941,269 字节，SHA-256 `d829ff1c0754bb54ca94bd0e3561d5702a15137b0483fb10026a02af0a9a45b2`。
- **许可证**：Apache License 2.0。完整上游原文随附于 [`third_party/tabm/LICENSE`](third_party/tabm/LICENSE)。代码与配置的版权归上游作者及其贡献者所有；DataForge 不声称对它们拥有原创权。
- **是否修改**：`third_party/tabm/` 下纳入的每个上游文件都与上述提交的对应文件**逐字节一致，未修改**。`third_party/tabm/PROVENANCE.json` 记录逐文件大小与 SHA-256，`src/dataforge/constants.py` 和测试保存相同的冻结哈希。

### 1.1 纳入的上游文件（9 个）

| 仓库路径（相对 `third_party/tabm/`） | 上游路径 | 纳入原因 |
|---|---|---|
| `LICENSE` | `LICENSE` | 随附上游 Apache-2.0 许可证原文 |
| `paper/bin/model.py` | `paper/bin/model.py` | 官方训练/评测入口 |
| `paper/lib/__init__.py` | `paper/lib/__init__.py` | 入口导入的包初始化 |
| `paper/lib/data.py` | `paper/lib/data.py` | 官方数据加载与缓存 |
| `paper/lib/deep.py` | `paper/lib/deep.py` | 官方模型组件 |
| `paper/lib/env.py` | `paper/lib/env.py` | 官方工作目录/数据/缓存路径解析 |
| `paper/lib/metrics.py` | `paper/lib/metrics.py` | 官方指标实现（二分类使用 `np.round`） |
| `paper/lib/util.py` | `paper/lib/util.py` | 官方配置/输出/工具函数 |
| `paper/pixi.toml` | `paper/pixi.toml` | 官方 `bin/model.py` 与 `lib/env.py` 要求 `paper/` 下存在此文件；仅作目录断言标记，不执行 Pixi |

**未纳入**：上游其他 `paper/bin` 脚本（`ensemble.py`、`evaluate.py`、`go.py`、`tune.py`）、`paper/tools`、历史 `paper/exp` 输出、上游 `paper/cache`、`paper/data`、Notebook、`tabm.py`/`tabm_reference.py`、`example.ipynb`、`test_code_blocks.py`、`uv.lock`、`paper/environment.yaml`、`paper/pixi.lock`、`paper/README.md`、仓库根 README/pyproject/Makefile、图片及其他无关文件。上游历史实验和数据不在本仓库中。

### 1.2 TabM 官方实验配置

- `configs/mlp-seed-0.toml`、`configs/mlp-seed-1.toml`、`configs/mlp-seed-2.toml` 是上游提交中 `paper/exp/mlp/why/classif-num-medium-0-wine/0-evaluation/{0,1,2}.toml` 的字节一致副本。
- `configs/tabm-seed-0.toml`、`configs/tabm-seed-1.toml`、`configs/tabm-seed-2.toml` 是上游提交中 `paper/exp/tabm/why/classif-num-medium-0-wine/0-evaluation/{0,1,2}.toml` 的字节一致副本。
- 这六份官方配置同样适用上游 Apache-2.0；逐文件上传路径、大小、SHA-256 见 [`configs/PROVENANCE.json`](configs/PROVENANCE.json)。六份配置是本次正式协议冻结的配置，本项目未改动其内容（包括 `n_epochs = -1`、学习率、权重衰减、模型结构等）。
- `configs/smoke/mlp-seed-0-1epoch.toml` **不是上游原文件**：它是本项目从 `configs/mlp-seed-0.toml` 派生的非正式冒烟配置，唯一差异是把 `n_epochs` 从 `-1` 改为 `1`，明确不用于正式运行；其派生关系和哈希记录在同一 `configs/PROVENANCE.json` 的 `nonformal_smoke` 下。

### 1.3 本项目对上游代码所做的工程包装

DataForge 没有修改任何官方 Python 文件，也没有插入模型或训练插桩。项目新增的是 `src/dataforge/` 下的薄包装、只读核验、数据准备与测试，以及 `configs/` 副本、`results/formal/` 归档、README 和来源记录。包装器用子进程调用官方入口，保存原始 stdout/stderr、退出码、命令与墙钟计时。

**TabM head-selection 辅助产物**：官方入口在满足条件时会写出 `seed-*-best-head-evaluation` 与 `seed-*-greedy-heads-evaluation` 目录。它们属于上游代码自动产生的辅助产物，保留在本地 `.work` 原始现场，没有归档进 Git，也不作为主结果。相关登记见 `results/formal/manifest.json` 的 `auxiliary` 字段。

## 2. 数据：TabM 官方 Wine 划分文件

- **分发包**：TabM 官方数据页 <https://huggingface.co/datasets/rototoHF/tabm-data> 提供的 `data.tar`。冻结归档为 1,034,147,840 字节，SHA-256 `d8038250c20a83f241bab822c32b71c622c032b8c25559e9ab26caeafca5385d`。该哈希是本地核验留痕值，上游未提供可对照的公开校验值。
- **本次只使用**：归档中的 `classif-num-medium-0-wine`，包含 8 个文件；不提取、不提交其他数据集或 Wine 的其他划分目录。数据本身永不进入 Git，由使用者从官方渠道取得并按 README 校验。
- **原始来源与归属**：Wine 来自 UCI Machine Learning Repository 的 Wine Quality 数据（原始来源声明 CC BY 4.0）；`classif-num-medium-0-wine` 是 Grinsztajn 等人的表格基准转换版本（OpenML 数据集 44091，版本 8），后经 TabM 官方 `data.tar` 分发。DataForge 不自制该数据，不对数据主张所有权或另行授权；再次分发或发表结果时请保留原作者、UCI、OpenML 与 TabM 数据页面的署名和许可说明。
- **DataForge 不做的事**：不把 OpenML 的原始转换版或 UCI 原始 CSV 冒充官方划分；不提交数据、缓存或压缩包；不更改标签、划分或文件内容。

## 3. 训练与核验依赖

`requirements.lock.txt` 是本机现有训练环境中 `pip freeze --all` 的 48 行原样副本，列出 PyTorch、NumPy、SciPy、scikit-learn、TensorBoard、delu、rtdl_num_embeddings、rtdl_revisiting_models 等第三方包及其确切版本。每个包适用其各自许可证；本仓库只记录锁定版本，不重新分发这些包的代码，也不改变其许可。

开发与核验用的 Ruff、pytest、NumPy、matplotlib 由系统提供，未安装进训练环境。

## 4. 项目原创部分的 MIT 许可及其边界

DataForge 原创部分——`src/dataforge/` 下的包装、核验、分析与数据准备代码，`tests/` 下的测试，以及本项目自行撰写的 README、指南、说明和文档等——采用 **MIT License**，版权行为 `Copyright (c) 2026 DataForge contributors`。完整许可全文见根目录 [`LICENSE`](LICENSE)。

MIT 许可**只覆盖上述项目原创部分**，不重新许可也不覆盖：

- `third_party/tabm/` 下的上游代码及随附的上游 `LICENSE` 原文，继续适用 Apache License 2.0，版权归上游作者及其贡献者所有；
- `configs/` 下的六份官方正式配置，作为上游文件继续适用 Apache License 2.0；`configs/smoke/mlp-seed-0-1epoch.toml` 是本项目从官方配置派生的非正式冒烟配置（派生关系见 §1.2），不是上游原文件，上游原配置的许可与署名要求不因该派生而改变；
- `requirements.lock.txt` 所列的第三方依赖，各自适用其许可证，本仓库不重新分发或重新许可这些包；
- Wine 数据及其官方划分文件，仍按原始来源署名（UCI Wine Quality，CC BY 4.0；转换版 OpenML 44091 v8；经 TabM 官方 `data.tar` 分发），DataForge 不对数据主张所有权或另行授权，数据也不在本仓库中分发。

因此，再分发或引用本仓库时请分别遵守：原创部分按 MIT；`third_party/tabm/` 与六份官方配置按 Apache-2.0（保留上游版权与许可声明）；使用数据时保留原始来源署名与许可说明。
