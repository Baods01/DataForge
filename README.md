# DataForge

**DataForge 是什么？** 它是一个小型、可核对的表格二分类对比工程：在一个固定的红酒数据集上，用未修改的官方代码和六份官方配置，让普通 MLP 与 TabM 在种子 0、1、2 下各训练一次，保存六次运行的原始小产物，并提供只读核验、汇总分析，以及在本机已有环境里重新运行六次并核对结果的入口。

**给谁看？** 第一次接触这个仓库的读者，以及想核对结果、确认数字是否可信或在本机复跑的人。你不需要先读过任何内部讨论，按下面的路线开始即可。

**先把三个词说清楚**

- **MLP**（多层感知机，multi-layer perceptron）：最普通的前馈神经网络基线，这里由两个全连接块组成。
- **TabM**：Gorishniy 等人提出的表格深度学习方法，在一个网络里并行放置多个预测头、共享计算并合并输出；这里用的是官方普通 TabM 配置（`k=32`，4 个块）。
- **比较目的**：在同一个数据划分、同一套训练配方下，看 TabM 的平均测试准确率是否高于 MLP，以及为此多用了多少参数、端到端多花了多少时间。

**结果先知道**：按事先约定的工程门槛，本机种子 0、1、2 的结果等级为“支持”（`supported`）：TabM 的平均测试准确率高于 MLP，代价是更多参数和更长的端到端耗时。具体数字、波动、比值、前提与不适用范围由脚本写在 [`results/analysis/README.md`](results/analysis/README.md)，那里先给主结果、定级、代价与两张图；本文件不手抄这些数值。等级只是对“本机上 TabM 平均准确率是否更高”的工程判定，**不是显著性证明**。

## 三条阅读路线

| 你想做什么 | 从哪里开始 | 需要准备 |
|---|---|---|
| **只看结果和图表** | [`results/analysis/README.md`](results/analysis/README.md)（主结果、定级、代价、两张嵌图） | 什么都不用装，也不用运行命令 |
| **核对已提交的六次原始记录** | 下面的“最短核验路径”；归档说明见 [`results/formal/README.md`](results/formal/README.md) | 系统 Python 与已安装的 numpy，设置 `PYTHONPATH` |
| **在本机重跑六次并核对** | [`docs/guide.md`](docs/guide.md) 的“正式复跑”与“只读核验新复跑”，再看 [`results/repro/README.md`](results/repro/README.md) | 仅限下文列出的已验证环境；其它硬件、全新 venv 未验证 |

> 想看 2027-01-02 那次已有环境重跑与归档是否一致，直接读 [`results/repro/README.md`](results/repro/README.md)：六次数值与归档一致，只有计时不同。原始正式证据始终在 [`results/formal/README.md`](results/formal/README.md)。

## 最短核验路径（只读）

在仓库根目录（PowerShell）执行；只有这一步不需要 `.venv`、GPU 或完整数据，只需要系统 Python 已装 numpy：

```powershell
$env:PYTHONPATH = "src"
python -m dataforge verify
```

- **成功看什么**：退出码 0，最后一行是 `RESULT: PASS (all six valid)`；前面会显示 `Archive verification (archive-only): runs 6/6 valid; archive checks 11/11` 与六行 `VALID ... checks=61/61`。这条命令只读，不写文件。
- **如果失败**：缺 numpy 会在导入阶段报 `ModuleNotFoundError`（可用 [`docs/guide.md`](docs/guide.md) 的“只读自检”先确认系统工具）；命令本身报失败项并退出 1 时，说明归档或校验记录与预期不符，先看它列出的失败项。
- **看到 PASS 之后去哪**：读结果去 [`results/analysis/README.md`](results/analysis/README.md)（由脚本生成，结果在前，适用范围与口径在后）；看原始归档说明去 [`results/formal/README.md`](results/formal/README.md)；看本机重跑复核去 [`results/repro/README.md`](results/repro/README.md)。想运行更多命令、看完整输出、数据准备、重跑步骤或口径细节，去 [`docs/guide.md`](docs/guide.md)。

## 能做什么、不能做什么

**已经验证可以做的**

- 只读核验仓库中的六次原始正式归档；本地有固定数据标签时，还能按官方 `np.round` 口径独立重算准确率。
- 只读生成汇总表、准确率与代价对比图、效率代价分析、两套原文参考与定级说明；不训练、不改原始证据。
- 在一套明确的已有环境里，按原配置、原种子、原顺序重新运行六次，并用 `verify-rerun` 逐种子对照归档。2027-01-02 实际结果是**一致**（准确率、参数量、预测与归档精确相等；只有墙钟等计时不同），记录见 [`results/repro/README.md`](results/repro/README.md)。

**能重跑的唯一已验证环境**

仅这套环境经过实际重跑验证：**Windows 11 + 仓内已有 `.venv`（Python 3.12.4、torch 2.2.0+cu118）+ 已准备的数据 + NVIDIA GeForce RTX 4060 Laptop GPU 8 GB**。其它 GPU、其它驱动、其它操作系统、全新创建的 `.venv` 以及从零安装依赖都没有验证，不在仓库已验证范围；仓库不含 `.venv`，也不提供安装教程或未实测的安装命令。没有这套 `.venv` 时，读结果、只读核验、只读分析和测试仍可进行，只是不能训练或正式复跑。

**不做的事**

- 不比较第二个基线、第二个数据集，不新增额外种子，不做调参搜索或额外消融；不做显著性检验，只有三个固定种子，结论只限本固定划分、本配置与本机条件。
- 不是完整研究报告，不包含报告正文、PDF 或演示文稿；分析汇总与图只是结果证据包。
- 不修改官方代码、六份官方配置或已归档的原始正式证据，也不把复跑记录当成原始正式证据或用来改写等级。

## 来源与许可

项目原创部分（`src/dataforge/`、`tests/` 和本项目自行撰写的文档等）采用 MIT 许可证，版权行为 `Copyright (c) 2026 DataForge contributors`，全文见根目录 [`LICENSE`](LICENSE)。MIT 不覆盖上游 TabM 代码、六份官方配置、第三方依赖和数据，它们沿用各自许可与署名，详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

上游 TabM 代码与官方配置来自 <https://github.com/yandex-research/tabm> 的固定提交 `b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c`（Apache-2.0，未修改）；数据来自 TabM 官方 `data.tar` 中的 `classif-num-medium-0-wine`（原始 Wine 来源 UCI Wine Quality，CC BY 4.0；转换版为 OpenML 44091 v8），不入 Git。完整来源、归属、许可与数据署名见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

## 文档索引

- [`docs/guide.md`](docs/guide.md)：深入参考——已验证环境与只读自检、数据准备、每条命令的开始条件/预期输出/写入文件、重跑与复跑核验步骤、指标口径、目录结构、已知限制。
- [`results/analysis/README.md`](results/analysis/README.md)：结果先行，主结果、定级、代价与两张图在前，口径与重算说明在后。
- [`results/formal/README.md`](results/formal/README.md)：原始六次正式归档的边界、排除项、复核方法与下一步。
- [`results/repro/README.md`](results/repro/README.md)：已有环境复跑复核摘要；仓库只保存说明与核验 JSON，不含复跑输出和日志。
- [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)：第三方来源与许可。
- [`docs/maintainers/analysis-review.md`](docs/maintainers/analysis-review.md)：内部技术复核记录（历史快照，维护者参考，非入门材料）。
