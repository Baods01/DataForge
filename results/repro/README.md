# 已有环境复跑复核记录（不是原始正式证据）

> **拿仓库的读者能做什么（先看这里）**：这个目录在仓库里只有这份说明和已保存的 [`verification.json`](verification.json) 可读——它们记录了 2027-01-02 在本机已有环境重跑六次后的逐种子对照与结论。**六次复跑产生的官方输出、checkpoint、日志和包装器记录都不在仓库**（都在被 `.gitignore` 排除的本地目录）。因此，拿到干净副本的读者**不能现场复查**：直接运行 `python -m dataforge verify-rerun` 会因找不到复跑记录/输出而报失败（`核验未通过`，退出码 1，并列出缺失项）。只有在本机已有那六次复跑产物（`.work/dataforge/runs/repro-v1/` 与 `third_party/tabm/paper/exp/dataforge-repro-v1/`）时，才能现场运行并看到下文记录的 `consistent` 结果；要在本机产生这些产物，请按 [`docs/guide.md`](../../docs/guide.md) 的“正式复跑”在这套已验证环境里重新运行六次。已验证的重跑环境仅限：Windows 11 + 仓内已有 `.venv`（Python 3.12.4、torch 2.2.0+cu118）+ 已准备数据 + NVIDIA GeForce RTX 4060 Laptop GPU 8 GB；其它 GPU、驱动、系统或全新 `.venv` 未验证。

这是一份小型、可入库的复核记录：2027-01-02，在本机**已有** `.venv`、已有冻结数据和已有依赖的前提下，按原配置、原种子、原顺序重新运行了六次正式配置，并用只读入口 `python -m dataforge verify-rerun` 逐次对照归档。它**不替代** [`results/formal/`](../formal/README.md) 的原始六次正式归档，不修改原 `manifest.json`、`verification.json` 或原始 `.work` 现场，也**不用于改写** [`results/analysis/`](../analysis/README.md) 的数值、图或定级；正式结论仍以分析证据包为准。

机器可读的完整核验结果见同目录的 [`verification.json`](verification.json)。本文件只做摘要和阅读指引。

## 1. 这次实际做了什么

- **环境**：Windows 11；已有的仓库 `.venv`（Python 3.12.4、torch 2.2.0+cu118，NVIDIA GeForce RTX 4060 Laptop GPU 8 GB，版本记录见 `requirements.lock.txt`）；系统 Python 3.12.4 与 numpy 2.2.4 负责只读核验。没有重建环境，没有安装、升级或降级任何包，没有下载数据，没有修改 `requirements.lock.txt`。
- **命令**（在仓库根执行，`$env:PYTHONPATH = "src"` 后）：

  ```powershell
  foreach ($method in 'mlp', 'tabm') {
      foreach ($seed in 0, 1, 2) {
          python -m dataforge run --method $method --seed $seed
          if ($LASTEXITCODE -ne 0) { throw "run failed: $method seed $seed" }
      }
  }
  ```

  六次顺序固定为 `mlp-seed-0 → mlp-seed-1 → mlp-seed-2 → tabm-seed-0 → tabm-seed-1 → tabm-seed-2`，使用的是仓库冻结的 `configs/<method>-seed-<n>.toml`，由未修改的官方 `paper/bin/model.py` 执行训练、验证早停、重载最佳 checkpoint 与最终评测。六次的包装器记录的 `exit_code` 全为 `0`。
- **复跑产物写在哪里**（都在被 `.gitignore` 排除的本地目录，不入库）：
  - 官方入口输出：`third_party/tabm/paper/exp/dataforge-repro-v1/<method>/seed-<n>-evaluation/0/`（含 `report.json`、`summary.json`、`predictions.npz`、`DONE`、`checkpoint.pt`、TensorBoard events 及官方训练日志）；TabM 的 `best-head` / `greedy-heads` 兄弟目录是官方自动产生的辅助产物，不参与主结果。
  - 包装器记录与原始日志：`.work/dataforge/runs/repro-v1/<method>-seed-<n>/`（`record.json`、`stdout.log`、`stderr.log`）。
  - 这些路径与原始正式归档 `results/formal/` 完全分开；复跑没有写入或改写 `results/formal/`。

## 2. 逐种子结果与归档的对照

准确率取官方 `report.json` 的 `metrics.test.accuracy`（冻结测试划分 537 条），参数量取 `report.json` 与 `summary.json` 的 `n_parameters`，端到端墙钟取包装器 `record.json` 的 `wall_clock_seconds`。下表准确率小数给出完整双精度值，百分点按小数 × 100 展示到 10 位小数。

| run | 复跑测试准确率：小数（百分点） | 归档正式测试准确率：小数（百分点） | 复跑 − 归档（百分点） | 复跑参数量 | 归档参数量 | 复跑端到端墙钟 s | 归档端到端墙钟 s |
|---|---|---|---|---|---|---|---|
| mlp-seed-0 | 0.7932960893854749（79.3296089385） | 0.7932960893854749（79.3296089385） | +0.000000 | 193106 | 193106 | 8.973884 | 8.514328 |
| mlp-seed-1 | 0.7746741154562383（77.4674115456） | 0.7746741154562383（77.4674115456） | +0.000000 | 193106 | 193106 | 14.295483 | 13.155848 |
| mlp-seed-2 | 0.776536312849162（77.6536312849） | 0.776536312849162（77.6536312849） | +0.000000 | 193106 | 193106 | 10.005948 | 9.370287 |
| tabm-seed-0 | 0.8063314711359404（80.6331471136） | 0.8063314711359404（80.6331471136） | +0.000000 | 896576 | 896576 | 13.804168 | 13.07828 |
| tabm-seed-1 | 0.8100558659217877（81.0055865922） | 0.8100558659217877（81.0055865922） | +0.000000 | 896576 | 896576 | 15.650069 | 14.322489 |
| tabm-seed-2 | 0.8044692737430168（80.4469273743） | 0.8044692737430168（80.4469273743） | +0.000000 | 896576 | 896576 | 14.048385 | 13.302175 |

**核验结论：`一致`（`verdict_code=consistent`，退出码 0）。** 六次复跑都技术有效，比较的每个字段都与归档正式结果精确相等（不使用任何容差）：

- **测试准确率**：六个种子的复跑小数与归档小数逐位相等，差值 `difference_decimal = 0.0`、`difference_pp = 0.0`（+0.000000 个百分点）。
- **实际参数量**：MLP 三次均 `193106`，TabM 三次均 `896576`，与归档逐次相等，差值为 0；也与固定预期一致。
- **报告与摘要**：复跑 `report.json` 与归档相比，除 `time` 外所有顶层字段相等；因此 train / val / test 各划分的 `score`、`accuracy`、`cross-entropy`、`roc-auc`、`best_step`、`config`、`n_parameters` 等逐值相等。`summary.json` 同样只有 `time` 不同，其 `scores`、`n_parameters`、`gpus`、`function` 与复跑报告一致。
- **预测**：六次复跑的 `predictions.npz` 与归档对应文件 SHA-256 全部相同（文件字节一致）；train/val/test 共 18 个概率数组逐位相同（`float32` 位模式相同）。
- **标签重算**：本次本机存在冻结的 `Y_train/Y_val/Y_test.npy`，`verify-rerun` 已核对它们的冻结大小与 SHA-256，并按官方 `np.round`（精确 0.5 判为类 0）从复跑预测独立重算了每个划分的准确率，与复跑报告一致。
- **检查计数**：全局检查 `11/11` 通过；每种子 `50/50` 通过（含逐划分的 `np.round` 标签重算检查）；`all_six_valid=true`、`all_comparisons_identical=true`、`differing_runs=[]`。

### 与计时有关的差异是正常的

- **端到端墙钟六次都比归档那次慢一些**：本次合计 `76.777937 s`，归档合计 `71.743407 s`，相差 `+5.034530 s`；逐次差值见上表与 `verification.json` 的 `timing_observation.wall_clock_seconds`。墙钟受机器负载等影响，**只作观测，不要求相等，不参与判定**；本次核验不会因为墙钟不同而报“有差异”。
- **官方内部 `report.time` 六次也都与归档不同**（例如 `mlp-seed-0` 复跑 `0:00:05.595361`、归档 `0:00:05.303210`），它只是入口内部 timer，仅作旁证；端到端口径始终是包装器 `record.wall_clock_seconds`（`time.perf_counter()` 包住 `Popen` 到 `wait()`），不是官方内部 timer。逐次字符串见 `verification.json` 的 `timing_observation.official_report_time`。
- 计时不同不等于数值不一致：本次判“一致”只依据准确率、参数量、报告/摘要除 `time` 外的字段以及预测数组的精确相等。

## 3. 如何查看和复查

**只读查看已保存的记录**：打开 `verification.json`，重点看 `runs[*].comparison`、`timing_observation`、`verdict` 与 `exit_code`。

**在本次复跑产物仍在原位时现场复查**：

```powershell
$env:PYTHONPATH = "src"
# 只读：重新核验并打印逐种子比较；不写任何文件
python -m dataforge verify-rerun
# 可选：另存一份 JSON（例如先写到 .work，避免误覆盖已入库记录）
python -m dataforge verify-rerun --output .work\dataforge\rerun-check.json
```

- **成功看什么**：首行 `Rerun verification: runs 6/6 valid; global checks 11/11`；每个种子一行 `VALID ... checks=50/50 comparison=identical` 及准确率/参数量对照；最后 `RESULT: CONSISTENT (all six valid; compared values identical to results/formal)`，退出码 0。墙钟行明确标注为仅观测。
- **失败是什么意思**：退出码 1。若判定为 `INVALID`，说明六次复跑记录/官方产物不齐、退出码非零、顺序或身份不符、配置/来源不符、报告与摘要/预测不一致等；看打印的失败项与 `checks_failed` 定位，缺失的本地复跑产物可以按 [`docs/guide.md`](../../docs/guide.md) 的“正式复跑”重跑补齐（不要让核验去改归档；干净副本没有这些产物，按上文只能读已保存记录）。若判定为 `DIFFERENT`，说明六次技术有效但某些比较字段与归档不相等，`runs[*].comparison.differing_fields` 会逐项列出；**不要调容差、改归档或挑种子来凑一致**，应如实报告差异。
- **标签可有可无**：本机冻结标签存在时附带逐划分 `np.round` 重算；若标签目录不在，就跳过这一项并在 `labels.recomputed_from_predictions` 标为 `false`，其余结构检查和与归档的比较仍照常执行。核验本身不需要 `.venv` 或 GPU。
- **想在本机再复跑一遍**：默认的 `repro-v1` 路径若已存在，固定入口会拒绝覆盖。换用新的 `--output-root`（必须在 `third_party/tabm/paper/exp/` 下）和 `--records-root`（必须在 `.work/` 下）后，把同样两个选项传给 `verify-rerun --output-root ... --records-root ...` 即可核验新路径；也可以自行移走旧的被忽略目录再按原命令重跑。**仍然是原来的两种方法 × 三个种子、原配置、原顺序，不新增模型、种子或调参，也不是重建环境**；并且只有在这套已验证环境（Windows 11 + 仓内已有 `.venv` + 已准备数据 + NVIDIA GeForce RTX 4060 Laptop GPU 8 GB）中才验证过，其它 GPU、驱动、系统或全新 `.venv` 未验证。新的复跑可能得到不同的墙钟，甚至末位数值不同；核验会按同一精确规则如实给出结论。

**记录边界**：本目录只有这次复跑的摘要与小型 JSON。官方完整输出、checkpoint、缓存、数据、`.venv` 和原始日志都不入库；`results/formal` 仍是原六次正式证据，`results/analysis` 仍是基于原六次正式证据生成的结论。
