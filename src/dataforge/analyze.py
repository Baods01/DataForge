"""Read-only, re-runnable analysis of the six archived formal runs.

The module consumes only ``results/formal`` (plus optional frozen Wine labels
for confusion matrices). It never trains, never launches the official entry and
never writes outside the chosen analysis output directory. All numeric values
in the generated JSON, CSV, figures and README come from the same in-memory
summary built here.
"""

from __future__ import annotations

import csv
import math
import statistics
from pathlib import Path
from typing import Any, Final

import numpy as np

from . import constants as c
from .integrity import load_json, parse_timer, sha256_file, write_json
from .metrics import binary_labels_from_probs, recompute_split
from .verify import verify_archive

ANALYSIS_DIR: Final = "results/analysis"
ANALYSIS_KIND: Final = "dataforge.formal-analysis"
ANALYSIS_VERSION: Final = 1
SUPPORT_MIN_D_PP: Final = 0.65
SUPPORT_MIN_W: Final = 2
DECISION_DECIMALS: Final = 9

LABEL_FILES: Final = ("Y_train.npy", "Y_val.npy", "Y_test.npy")
OUTPUT_SUMMARY_JSON: Final = "summary.json"
OUTPUT_RUNS_CSV: Final = "summary_runs.csv"
OUTPUT_METHODS_CSV: Final = "summary_methods.csv"
OUTPUT_DIFFERENCES_CSV: Final = "seed_differences.csv"
OUTPUT_CONFUSION_CSV: Final = "confusion_matrices.csv"
OUTPUT_ACCURACY_FIGURE: Final = "accuracy_by_seed.png"
OUTPUT_COST_FIGURE: Final = "cost_comparison.png"
OUTPUT_README: Final = "README.md"
OUTPUT_FILES: Final = (
    OUTPUT_SUMMARY_JSON,
    OUTPUT_RUNS_CSV,
    OUTPUT_METHODS_CSV,
    OUTPUT_DIFFERENCES_CSV,
    OUTPUT_CONFUSION_CSV,
    OUTPUT_ACCURACY_FIGURE,
    OUTPUT_COST_FIGURE,
    OUTPUT_README,
)

GRADE_RULES_ZH: Final[dict[str, str]] = {
    "supported": "支持：D ≥ 0.65 个百分点且 W ≥ 2",
    "partially_supported": "部分支持：D > 0，但不满足“D ≥ 0.65 个百分点且 W ≥ 2”",
    "not_supported": "不支持：证据有效且 D ≤ 0",
    "insufficient_evidence": "证据不足：有效正式运行不齐、协议被破坏或关键原始记录缺失",
}

CONFUSION_NOTE_ZH: Final = (
    "逐种子测试混淆矩阵仅作透明性说明，不新增验收线，也不替代准确率；"
    "矩阵行=真实标签、列=预测标签，预测标签由归档 float32 概率经 np.round 得到。"
)

LITERATURE_REFERENCES: Final[tuple[dict[str, Any], ...]] = (
    {
        "id": "paper_table19_wine_single_model",
        "label_zh": "论文附录 Table 19（Wine，Single model 列）",
        "source": (
            "Gorishniy, Kotelnikov, Babenko. TabM: Advancing Tabular Deep Learning "
            "with Parameter-Efficient Ensembling. ICLR 2025, Appendix Table 19, wine."
        ),
        "mlp": {"mean_decimal": 0.7778, "std_as_reported": 0.0153, "reported": "0.7778±0.0153"},
        "tabm": {"mean_decimal": 0.7943, "std_as_reported": 0.0124, "reported": "0.7943±0.0124"},
        "is_local_result": False,
        "note_zh": "原文侧汇总参考；“±”的统计口径按原文，不套用本机 n−1 口径，也不与本机结果混算。",
    },
    {
        "id": "author_same_split_15_seed_old_report",
        "label_zh": "作者同划分 15 种子旧报告（0 号划分）",
        "source": (
            "Author repository saved raw reports for split 0 with 15 seeds, as recorded in the "
            "project's frozen protocol; not re-read from the author repository by this analysis."
        ),
        "mlp": {
            "mean_decimal": 0.790068,
            "std_as_reported": 0.013063,
            "reported": "0.790068±0.013063",
        },
        "tabm": {
            "mean_decimal": 0.803104,
            "std_as_reported": 0.006314,
            "reported": "0.803104±0.006314",
        },
        "is_local_result": False,
        "note_zh": (
            "原文侧历史参考，不使用本机六次运行；与本机结果分开呈现，不混算、不只挑其中一套。"
        ),
    },
)


def grade_result(
    D_pp: float | None,
    W: int | None,
    evidence_valid: bool,
    n_paired_seeds: int = len(c.SEEDS),
) -> dict[str, Any]:
    """Apply the frozen four-level grading rule.

    Thresholds are compared after rounding ``D`` to nine decimal places in
    percentage points so that a mathematically exact boundary of 0.65 is not
    lost to binary floating-point representation (1e-9 pp is far below the
    resolution of the raw accuracy values).
    """

    base: dict[str, Any] = {
        "evidence_valid": bool(evidence_valid),
        "D_pp_for_decision": None if D_pp is None else round(float(D_pp), DECISION_DECIMALS),
        "W": W,
        "n_paired_seeds": n_paired_seeds,
        "thresholds": {"D_pp_min_inclusive": SUPPORT_MIN_D_PP, "W_min": SUPPORT_MIN_W},
    }
    enough = (
        evidence_valid and D_pp is not None and W is not None and n_paired_seeds == len(c.SEEDS)
    )
    if not enough:
        code = "insufficient_evidence"
    else:
        decision = round(float(D_pp), DECISION_DECIMALS)
        if decision >= SUPPORT_MIN_D_PP and W >= SUPPORT_MIN_W:
            code = "supported"
        elif decision > 0:
            code = "partially_supported"
        else:
            code = "not_supported"
    return {
        **base,
        "grade": code,
        "grade_zh": GRADE_RULES_ZH[code].split("：", 1)[0],
        "rule_zh": GRADE_RULES_ZH[code],
    }


def summarize_values(values: list[float], *, include_median: bool = False) -> dict[str, Any]:
    """Return n, arithmetic mean, sample std (n-1), min, max and range."""

    data = [float(value) for value in values]
    result: dict[str, Any] = {"n": len(data), "values": data}
    if not data:
        result.update({"mean": None, "sample_std": None, "min": None, "max": None, "range": None})
    else:
        mean = math.fsum(data) / len(data)
        result.update(
            {
                "mean": mean,
                "sample_std": statistics.stdev(data) if len(data) > 1 else None,
                "min": min(data),
                "max": max(data),
                "range": max(data) - min(data),
            }
        )
    if include_median:
        result["median"] = float(statistics.median(data)) if data else None
    return result


def seed_differences(
    mlp_by_seed: dict[int, float], tabm_by_seed: dict[int, float]
) -> tuple[list[dict[str, Any]], float | None, int]:
    """Return per-seed differences in percentage points, their mean D and W."""

    rows: list[dict[str, Any]] = []
    for seed in c.SEEDS:
        if seed not in mlp_by_seed or seed not in tabm_by_seed:
            continue
        mlp = float(mlp_by_seed[seed])
        tabm = float(tabm_by_seed[seed])
        difference_decimal = tabm - mlp
        rows.append(
            {
                "seed": seed,
                "mlp_test_accuracy_decimal": mlp,
                "tabm_test_accuracy_decimal": tabm,
                "difference_decimal": difference_decimal,
                "difference_pp": difference_decimal * 100.0,
                "tabm_higher": tabm > mlp,
                "tie": tabm == mlp,
            }
        )
    D_pp = math.fsum(row["difference_pp"] for row in rows) / len(rows) if rows else None
    W = sum(1 for row in rows if row["tabm_higher"])
    return rows, D_pp, W


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _display_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return f"<external>/{path.name}"


def _resolve_output_dir(root: Path, output_dir: Path | str | None) -> Path:
    if output_dir is None:
        out = root / ANALYSIS_DIR
    else:
        out = Path(output_dir)
        if not out.is_absolute():
            out = Path.cwd() / out
    out = out.resolve()
    formal = (root / c.ARCHIVE_DIR).resolve()
    if out in (root, formal) or out.is_relative_to(formal) or formal.is_relative_to(out):
        raise ValueError(
            "refusing to write analysis outputs into the repository root, results/formal "
            "or an ancestor of results/formal"
        )
    return out


def _resolve_labels(root: Path, labels_dir: Path | str | None) -> tuple[Path | None, list[str]]:
    warnings: list[str] = []
    auto = root / c.PAPER_DIR / "data" / c.DATASET_NAME
    explicit = labels_dir is not None
    if explicit:
        candidate = Path(labels_dir)
        if not candidate.is_absolute():
            rooted = root / candidate
            candidate = rooted if rooted.exists() else candidate.resolve()
    else:
        candidate = auto
    if not candidate.is_dir():
        if explicit:
            raise ValueError(f"labels directory not found: {labels_dir}")
        return None, warnings
    missing = [name for name in LABEL_FILES if not (candidate / name).is_file()]
    if missing:
        if explicit:
            raise ValueError(f"labels directory is missing required files: {missing}")
        return None, warnings
    for name in LABEL_FILES:
        if sha256_file(candidate / name) != c.DATASET_FILES[name]["sha256"]:
            message = f"local {name} does not match the frozen dataset SHA-256"
            if explicit:
                raise ValueError(message)
            warnings.append(f"{message}; labels are not used")
            return None, warnings
    return candidate.resolve(), warnings


def _safe_verify(root: Path, labels_dir: Path | None) -> dict[str, Any]:
    try:
        return verify_archive(root=root, labels_dir=labels_dir)
    except Exception as error:  # noqa: BLE001 - an invalid archive must still yield a graded output
        return {
            "tool": "dataforge verify",
            "verification_version": 1,
            "mode": "archive+labels" if labels_dir is not None else "archive-only",
            "all_valid": False,
            "all_six_valid": False,
            "runs_checked": 0,
            "valid_runs": 0,
            "archive_checks_passed": 0,
            "archive_checks_total": 0,
            "archive_checks_failed": [],
            "archive_failures": {},
            "error": f"{type(error).__name__}: {error}",
            "runs": [],
        }


def _condensed_verification(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "tool": report.get("tool", "dataforge verify"),
        "verification_version": report.get("verification_version"),
        "mode": report.get("mode"),
        "manifest": report.get("manifest"),
        "all_valid": bool(report.get("all_valid")),
        "all_six_valid": bool(report.get("all_six_valid")),
        "runs_checked": report.get("runs_checked", 0),
        "valid_runs": report.get("valid_runs", 0),
        "archive_checks_passed": report.get("archive_checks_passed"),
        "archive_checks_total": report.get("archive_checks_total"),
        "archive_checks_failed": list(report.get("archive_checks_failed", [])),
        "archive_failures": dict(report.get("archive_failures", {})),
        "error": report.get("error"),
        "runs": [
            {
                "key": run.get("key"),
                "method": run.get("method"),
                "seed": run.get("seed"),
                "status": run.get("status"),
                "checks_passed": run.get("checks_passed"),
                "checks_total": run.get("checks_total"),
                "checks_failed": list(run.get("checks_failed", [])),
                "failures": dict(run.get("failures", {})),
            }
            for run in report.get("runs", [])
        ],
    }


def _empty_run(key: str, method: str, seed: int, status: str, issues: list[str]) -> dict[str, Any]:
    return {
        "run_key": key,
        "method": method,
        "seed": seed,
        "status": status,
        "issues": issues,
        "test_accuracy_decimal": None,
        "test_accuracy_percent": None,
        "correct_test": None,
        "test_count": c.SPLIT_SIZES["test"],
        "n_parameters": None,
        "wall_clock_seconds": None,
        "official_report_time_secondary": {
            "string": None,
            "seconds": None,
            "role": "secondary_corroboration_only",
        },
        "test_confusion_matrix": None,
    }


def _read_run(
    formal_dir: Path,
    key: str,
    method: str,
    seed: int,
    labels_test: np.ndarray | None,
) -> dict[str, Any]:
    run_dir = formal_dir / "runs" / key
    report = load_json(run_dir / "report.json")
    summary = load_json(run_dir / "summary.json")
    record = load_json(run_dir / "record.json")

    if record.get("exit_code") != 0:
        raise ValueError(f"record exit_code is {record.get('exit_code')!r}, expected 0")
    if record.get("run_key") != key or record.get("method") != method or record.get("seed") != seed:
        raise ValueError("record run_key/method/seed do not match the canonical run key")
    wall_clock = record.get("wall_clock_seconds")
    if not _is_number(wall_clock) or float(wall_clock) <= 0:
        raise ValueError(f"record wall_clock_seconds is invalid: {wall_clock!r}")

    config = report.get("config", {})
    if config.get("seed") != seed:
        raise ValueError(f"report config seed is {config.get('seed')!r}, expected {seed}")
    expected_arch = {"mlp": "plain", "tabm": "tabm"}[method]
    observed_arch = config.get("model", {}).get("arch_type")
    if observed_arch != expected_arch:
        raise ValueError(f"report arch_type is {observed_arch!r}, expected {expected_arch}")

    accuracy = report.get("metrics", {}).get("test", {}).get("accuracy")
    if not _is_number(accuracy) or not 0.0 <= float(accuracy) <= 1.0:
        raise ValueError(f"report test accuracy is invalid: {accuracy!r}")
    accuracy = float(accuracy)
    summary_accuracy = summary.get("scores", {}).get("test")
    if not _is_number(summary_accuracy) or abs(float(summary_accuracy) - accuracy) > 1e-12:
        raise ValueError("summary.scores.test does not match report.metrics.test.accuracy")

    n_parameters = report.get("n_parameters")
    if (
        not isinstance(n_parameters, int)
        or isinstance(n_parameters, bool)
        or n_parameters <= 0
        or summary.get("n_parameters") != n_parameters
    ):
        raise ValueError("report/summary n_parameters is missing, invalid or inconsistent")
    if report.get("time") != summary.get("time"):
        raise ValueError("report.time and summary.time differ")
    official_seconds = parse_timer(report["time"])

    with np.load(run_dir / "predictions.npz", allow_pickle=False) as archive:
        if "test" not in archive.files:
            raise ValueError("predictions.npz has no 'test' array")
        probs = np.asarray(archive["test"])
    if probs.ndim != 1 or probs.shape[0] != c.SPLIT_SIZES["test"]:
        raise ValueError(f"test predictions have unexpected shape {probs.shape}")
    if not np.issubdtype(probs.dtype, np.floating) or not bool(np.isfinite(probs).all()):
        raise ValueError("test predictions are not finite floating-point values")
    if float(probs.min()) < 0.0 or float(probs.max()) > 1.0:
        raise ValueError("test predictions fall outside [0, 1]")

    result: dict[str, Any] = {
        "run_key": key,
        "method": method,
        "seed": seed,
        "status": "valid",
        "issues": [],
        "test_accuracy_decimal": accuracy,
        "test_accuracy_percent": accuracy * 100.0,
        "correct_test": None,
        "test_count": int(probs.shape[0]),
        "n_parameters": n_parameters,
        "wall_clock_seconds": float(wall_clock),
        "official_report_time_secondary": {
            "string": report["time"],
            "seconds": official_seconds,
            "role": "secondary_corroboration_only",
        },
        "test_confusion_matrix": None,
    }

    if labels_test is not None:
        truth = np.asarray(labels_test)
        if truth.shape != probs.shape:
            raise ValueError(f"Y_test shape {truth.shape} does not match predictions {probs.shape}")
        recomputed = recompute_split(truth, probs)
        difference = abs(float(recomputed["recomputed"]) - accuracy)
        if difference > 1e-12:
            raise ValueError(
                "np.round recomputation from Y_test.npy does not match the reported test accuracy"
            )
        predicted = binary_labels_from_probs(probs)
        matrix = [
            [
                int(np.count_nonzero((truth == true_label) & (predicted == pred_label)))
                for pred_label in (0, 1)
            ]
            for true_label in (0, 1)
        ]
        correct = int(recomputed["correct_count"])
        result["correct_test"] = correct
        result["test_confusion_matrix"] = {
            "rule": c.PROBABILITY_RULE,
            "labels": [0, 1],
            "rows": "true label",
            "columns": "predicted label",
            "matrix_true_rows_pred_cols": matrix,
            "correct": correct,
            "incorrect": int(truth.size) - correct,
            "recomputed_accuracy_decimal": float(recomputed["recomputed"]),
            "reported_accuracy_decimal": accuracy,
            "abs_difference": difference,
            "exact_half_ties": recomputed["exact_half_ties"],
            "note_zh": CONFUSION_NOTE_ZH,
        }
    return result


def _ratio_block(
    numerator_value: float | int | None,
    denominator_value: float | int | None,
    numerator: dict[str, Any],
    denominator: dict[str, Any],
) -> dict[str, Any] | None:
    if numerator_value is None or denominator_value is None or denominator_value == 0:
        return None
    ratio = float(numerator_value) / float(denominator_value)
    return {
        "numerator": numerator,
        "denominator": denominator,
        "ratio": ratio,
        "absolute_difference": float(numerator_value) - float(denominator_value),
        "relative_increase_percent": (ratio - 1.0) * 100.0,
    }


def _build_tradeoff(
    *,
    evidence_valid: bool,
    D_pp: float | None,
    W: int,
    n_paired: int,
    grading: dict[str, Any],
    parameter_ratio: dict[str, Any] | None,
    wall_ratio: dict[str, Any] | None,
    paired_wall: list[dict[str, Any]],
) -> dict[str, Any]:
    param_sentence = "参数量倍数不可用（有效运行不足或三次参数量不一致）"
    if parameter_ratio is not None:
        ratio = parameter_ratio["ratio"]
        num = int(parameter_ratio["numerator"]["value"])
        den = int(parameter_ratio["denominator"]["value"])
        param_sentence = (
            f"参数量是 MLP 的 {ratio:.4f} 倍（分子 TabM {num:,} ÷ 分母 MLP {den:,}，"
            f"绝对差 {int(parameter_ratio['absolute_difference']):+,} 个参数，"
            f"相对 MLP {parameter_ratio['relative_increase_percent']:+.2f}%）"
        )
    wall_sentence = "端到端墙钟耗时倍数不可用（有效配对不足）"
    slower = faster = tied = 0
    if wall_ratio is not None:
        ratio = wall_ratio["ratio"]
        num_s = wall_ratio["numerator"]["value"]
        den_s = wall_ratio["denominator"]["value"]
        if ratio > 1:
            direction = "更慢"
        elif ratio < 1:
            direction = "更快"
        else:
            direction = "持平"
        slower = sum(1 for row in paired_wall if row["tabm_slower"])
        faster = sum(1 for row in paired_wall if row["tabm_faster"])
        tied = sum(1 for row in paired_wall if row["tabm_tied"])
        wall_sentence = (
            f"端到端墙钟中位数为 MLP 的 {ratio:.4f} 倍（分子 TabM 中位数 {num_s:.6f} s ÷ "
            f"分母 MLP 中位数 {den_s:.6f} s，中位数多 {wall_ratio['absolute_difference']:.6f} s，"
            f"相对 MLP {wall_ratio['relative_increase_percent']:+.2f}%，即 TabM {direction}）；"
            f"逐种子配对看，TabM {slower}/{len(paired_wall)} 次更慢、{faster} 次更快、{tied} 次持平"
        )
    tradeoff: dict[str, Any] = {
        "evidence_valid": evidence_valid,
        "accuracy_gain_D_pp": D_pp,
        "seeds_tabm_higher_W": W,
        "n_paired_seeds": n_paired,
        "parameter_ratio_tabm_over_mlp": None
        if parameter_ratio is None
        else parameter_ratio["ratio"],
        "wall_clock_median_ratio_tabm_over_mlp": None
        if wall_ratio is None
        else wall_ratio["ratio"],
        "seeds_tabm_slower": slower,
        "seeds_tabm_faster": faster,
        "seeds_tied": tied,
    }
    if not evidence_valid or D_pp is None or grading["grade"] == "insufficient_evidence":
        tradeoff["answer_zh"] = (
            "证据不足：有效正式运行不齐、协议被破坏或关键原始记录缺失，因此不对"
            "“收益是否抵得上代价”下结论，也不据现有部分记录定级。"
        )
        return tradeoff
    if D_pp > 0:
        gain = (
            f"在本固定划分、本配置、本机条件与种子 0/1/2 下，TabM 的测试准确率均值比 MLP "
            f"高 {D_pp:.4f} 个百分点（D > 0，{W}/{n_paired} 个种子更高）"
        )
        cost = f"代价是{param_sentence}；{wall_sentence}"
        if grading["grade"] == "supported":
            verdict = (
                "按事先冻结的规则，这一优势（D ≥ 0.65 个百分点且 W ≥ 2）达到实际意义门槛："
                "以准确率为先、且可接受上述参数与耗时开销为前提，可以认为这组三跑中收益"
                "抵得上代价；若部署对参数预算或时延有硬约束，代价仍可能不可接受，"
                "也不能外推为普遍值得。"
            )
        else:
            verdict = (
                "但该优势未同时满足“D ≥ 0.65 个百分点且 W ≥ 2”的冻结门槛，只能算正向迹象；"
                "现有三跑不足以判定这份收益抵得上参数与时间代价。"
            )
    else:
        gain = (
            "本实验未观察到 TabM 的平均准确率优势："
            f"D = {D_pp:.4f} 个百分点（W = {W}/{n_paired}，D ≤ 0）"
        )
        cost = f"与此同时，{param_sentence}；{wall_sentence}"
        verdict = "因此在本数据上没有换回准确率收益，付出的参数与时间代价未得到主指标回报。"
    tradeoff["answer_zh"] = f"{gain}；{cost}。{verdict}"
    return tradeoff


def _write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        for row in rows:
            writer.writerow(["" if value is None else value for value in row])


def _plots() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    return plt


def _method_colors() -> dict[str, str]:
    return {"mlp": "#4C72B0", "tabm": "#DD8452"}


def _method_label(method: str) -> str:
    return "MLP" if method == "mlp" else "TabM"


def _save_accuracy_figure(path: Path, summary: dict[str, Any]) -> None:
    plt = _plots()
    methods = summary["methods"]
    fig, (ax_seed, ax_mean) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    colors = _method_colors()
    have_any = False
    for method in c.METHODS:
        block = methods[method]
        seeds = block["seeds"]
        values = block["test_accuracy"]["percent"]["values"]
        if not seeds:
            continue
        have_any = True
        label = _method_label(method)
        ax_seed.plot(
            seeds,
            values,
            marker="o",
            linewidth=2,
            markersize=7,
            color=colors[method],
            label=label,
        )
        for seed, value in zip(seeds, values, strict=True):
            ax_seed.annotate(
                f"{value:.2f}",
                (seed, value),
                textcoords="offset points",
                xytext=(0, 8 if method == "tabm" else -14),
                ha="center",
                fontsize=8,
                color=colors[method],
            )
    if have_any:
        ax_seed.set_xticks(list(c.SEEDS))
        ax_seed.set_xlabel("Seed")
        ax_seed.set_ylabel("Test accuracy (%)")
        ax_seed.set_title("Per-seed test accuracy")
        ax_seed.grid(True, axis="y", alpha=0.3)
        ax_seed.legend(frameon=False)
        ax_seed.margins(y=0.18)
    else:
        ax_seed.text(0.5, 0.5, "No valid runs available", ha="center", va="center")

    bar_methods = [method for method in c.METHODS if methods[method]["seeds"]]
    x_positions = list(range(len(bar_methods)))
    if bar_methods:
        means = [methods[method]["test_accuracy"]["percent"]["mean"] for method in bar_methods]
        stds = [methods[method]["test_accuracy"]["percent"]["sample_std"] for method in bar_methods]
        plotted_values: list[float] = []
        for x_position, method, mean, std in zip(
            x_positions, bar_methods, means, stds, strict=True
        ):
            color = colors[method]
            ax_mean.errorbar(
                [x_position],
                [mean],
                yerr=[0.0 if std is None else std],
                fmt="o",
                markersize=10,
                color=color,
                ecolor=color,
                capsize=8,
                elinewidth=2,
                zorder=3,
                label=_method_label(method),
            )
            ax_mean.annotate(
                f"{mean:.2f}%" + ("" if std is None else f"\n±{std:.2f} pp"),
                (x_position, mean + (0.0 if std is None else std)),
                textcoords="offset points",
                xytext=(0, 6),
                ha="center",
                fontsize=8,
            )
            seeds = methods[method]["seeds"]
            values = methods[method]["test_accuracy"]["percent"]["values"]
            offsets = np.linspace(-0.12, 0.12, len(values)) if len(values) > 1 else [0.0]
            ax_mean.scatter(
                [x_position + float(dx) for dx in offsets],
                values,
                s=22,
                color="black",
                zorder=3,
                label="Individual seed" if method == bar_methods[0] else None,
            )
            plotted_values.extend(values)
            plotted_values.append(mean)
            plotted_values.append(mean + (0.0 if std is None else std))
            plotted_values.append(mean - (0.0 if std is None else std))
        ax_mean.set_xticks(x_positions)
        ax_mean.set_xticklabels([_method_label(method) for method in bar_methods])
        ax_mean.set_ylabel("Test accuracy (%)")
        ax_mean.set_title("Three-seed mean ± sample std (n−1)")
        ax_mean.grid(True, axis="y", alpha=0.3)
        low = min(plotted_values)
        high = max(plotted_values)
        span = high - low
        ax_mean.set_ylim(low - 0.35 * span, high + 0.55 * span)
        ax_mean.set_xlim(-0.6, len(bar_methods) - 0.4)
        ax_mean.legend(frameon=False, loc="lower center", ncol=3, fontsize=8)
    else:
        ax_mean.text(0.5, 0.5, "No valid runs available", ha="center", va="center")

    fig.suptitle("Wine test accuracy: per-seed runs and three-seed mean")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=160, metadata={"Software": "DataForge analyze"})
    plt.close(fig)


def _save_cost_figure(path: Path, summary: dict[str, Any]) -> None:
    plt = _plots()
    methods = summary["methods"]
    comparison = summary["comparison"]
    colors = _method_colors()
    fig, (ax_params, ax_wall) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    param_methods = [
        method for method in c.METHODS if methods[method]["n_parameters"]["value"] is not None
    ]
    if param_methods:
        values = [methods[method]["n_parameters"]["value"] for method in param_methods]
        bars = ax_params.bar(
            range(len(param_methods)),
            values,
            width=0.55,
            color=[colors[method] for method in param_methods],
            alpha=0.8,
        )
        for bar, value in zip(bars, values, strict=True):
            ax_params.annotate(
                f"{int(value):,}",
                (bar.get_x() + bar.get_width() / 2, value),
                textcoords="offset points",
                xytext=(0, 5),
                ha="center",
                fontsize=9,
            )
        ax_params.set_xticks(range(len(param_methods)))
        ax_params.set_xticklabels([_method_label(method) for method in param_methods])
        ax_params.set_ylabel("Instantiated parameters")
        ax_params.set_title("Parameters")
        ax_params.grid(True, axis="y", alpha=0.3)
        ax_params.margins(y=0.15)
        ratio = comparison["n_parameters"]["ratio_tabm_over_mlp"]
        if ratio is not None:
            ax_params.text(
                0.5,
                0.94,
                f"TabM / MLP = {ratio['ratio']:.3f}×",
                transform=ax_params.transAxes,
                ha="center",
                va="top",
                fontsize=9,
            )
    else:
        ax_params.text(0.5, 0.5, "No consistent parameter counts", ha="center", va="center")
        ax_params.set_title("Parameters")

    paired = comparison["wall_clock"]["per_seed_paired"]
    have_wall = False
    for method in c.METHODS:
        block = methods[method]
        seeds = block["seeds"]
        values = block["wall_clock_seconds"]["values"]
        if not seeds:
            continue
        have_wall = True
        x_base = c.METHODS.index(method)
        offsets = (
            np.linspace(-0.10, 0.10, len(values)) if len(values) > 1 else np.zeros(len(values))
        )
        total = len(values)
        for index, (offset, seed, value) in enumerate(zip(offsets, seeds, values, strict=True)):
            ax_wall.scatter(
                x_base + float(offset),
                value,
                s=46,
                color=colors[method],
                zorder=3,
                edgecolors="black",
                linewidths=0.4,
            )
            if index == 0 and total > 1:
                annotation_offset, alignment = (-10, -16), "right"
            elif index == total - 1 and total > 1:
                annotation_offset, alignment = (10, -18), "left"
            else:
                annotation_offset, alignment = (10, 8), "left"
            ax_wall.annotate(
                f"s{seed}: {value:.2f}",
                (x_base + float(offset), value),
                textcoords="offset points",
                xytext=annotation_offset,
                ha=alignment,
                fontsize=7.5,
                color=colors[method],
            )
        median = block["wall_clock_seconds"]["median"]
        ax_wall.hlines(
            median,
            x_base - 0.27,
            x_base + 0.27,
            colors=colors[method],
            linestyles="--",
            linewidth=1.8,
            zorder=2,
        )
        ax_wall.annotate(
            f"median {median:.3f} s",
            (x_base, median),
            textcoords="offset points",
            xytext=(0, 6),
            ha="center",
            fontsize=8,
            color=colors[method],
        )
    if have_wall:
        ax_wall.set_xticks(range(len(c.METHODS)))
        ax_wall.set_xticklabels([_method_label(method) for method in c.METHODS])
        ax_wall.set_xlim(-0.55, len(c.METHODS) - 0.25)
        ax_wall.set_ylabel("End-to-end wall clock (s)")
        ax_wall.set_title("End-to-end wall clock: per-seed runs and median")
        ax_wall.grid(True, axis="y", alpha=0.3)
        ax_wall.margins(y=0.22)
        wall_ratio = comparison["wall_clock"]["median_ratio_tabm_over_mlp"]
        if wall_ratio is not None:
            ax_wall.text(
                0.5,
                0.04,
                f"Median ratio TabM / MLP = {wall_ratio['ratio']:.3f}×"
                f" (paired runs: {len(paired)})",
                transform=ax_wall.transAxes,
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
    else:
        ax_wall.text(0.5, 0.5, "No valid wall-clock records", ha="center", va="center")
        ax_wall.set_title("End-to-end wall clock")

    fig.suptitle("Cost of the two methods on the same machine and protocol")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=160, metadata={"Software": "DataForge analyze"})
    plt.close(fig)


def _fmt_dec(value: float | None, places: int = 6) -> str:
    return "—" if value is None else f"{value:.{places}f}"


def _fmt_pp(value: float | None, places: int = 4) -> str:
    return "—" if value is None else f"{value:.{places}f}"


def _render_readme(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    add = lines.append
    inputs = summary["inputs"]
    validity = summary["evidence_validity"]
    methods = summary["methods"]
    comparison = summary["comparison"]
    grading = summary["grading"]
    tradeoff = summary["tradeoff"]
    confusion = summary["confusion_matrices"]

    add("# 正式结果分析证据包")
    add("")
    add(
        "> **只想看结果，不需要运行任何命令。** 下面第 1 节直接给出主结果、定级与代价，"
        "并嵌入两张图；重算/试跑说明与口径都在结果之后。本目录是分析证据包，不是完整研究报告，"
        "不包含报告正文或演示文稿。"
    )
    add(">")
    add(
        "> **本目录是生成物。** 它由 `python -m dataforge analyze` 只读消费 `results/formal/` 中"
        "六次正式运行的原始小产物后整体生成；数值、表、图与本文件出自同一次分析，重跑会整体"
        "重写本目录。要改措辞、表格或图，请修改生成脚本 `src/dataforge/analyze.py` 后重跑，"
        "不要手改本目录中的产物。脚本不训练、不重跑、不新增种子，也不修改 `results/formal/`。"
    )
    add("")
    add("## 1. 先看结果")
    add("")
    add("### 1.1 证据有效性")
    add("")
    mode = validity["verification_mode"] or "unknown"
    add(
        f"只读核验模式 `{mode}`，`{validity['valid_runs']}/"
        f"{validity['runs_checked']}` 次有效运行，`all_valid={validity['all_valid']}`，"
        f"归档级检查 `{validity['archive_checks_passed']}/"
        f"{validity['archive_checks_total']}` 通过。"
    )
    if validity["issues"]:
        add("")
        add("证据问题：")
        for issue in validity["issues"]:
            add(f"- {issue}")
    add("")
    add("### 1.2 主结果：测试准确率（三种子逐次、均值±样本标准差、范围）")
    add("")
    add(
        "| 方法 | seed 0：小数（百分点） | seed 1：小数（百分点） | seed 2：小数（百分点） | "
        "均值±样本标准差（小数） | 均值±样本标准差（百分点） | 范围（小数） | 范围（百分点） |"
    )
    add("|---|---|---|---|---|---|---|---|")

    def seed_cell(method: str, seed: int) -> str:
        for run in summary["runs"]:
            if run["method"] == method and run["seed"] == seed and run["status"] == "valid":
                return (
                    f"{_fmt_dec(run['test_accuracy_decimal'])}"
                    f"（{_fmt_pp(run['test_accuracy_percent'])}）"
                )
        return "—"

    for method in c.METHODS:
        block = methods[method]
        dec = block["test_accuracy"]["decimal"]
        pct = block["test_accuracy"]["percent"]
        mean_std_dec = (
            f"{_fmt_dec(dec['mean'])}±{_fmt_dec(dec['sample_std'])}"
            if dec["mean"] is not None and dec["sample_std"] is not None
            else _fmt_dec(dec["mean"])
        )
        mean_std_pct = (
            f"{_fmt_pp(pct['mean'])}±{_fmt_pp(pct['sample_std'])}"
            if pct["mean"] is not None and pct["sample_std"] is not None
            else _fmt_pp(pct["mean"])
        )
        range_dec = (
            f"{_fmt_dec(dec['range'])}（{_fmt_dec(dec['min'])}–{_fmt_dec(dec['max'])}）"
            if dec["range"] is not None
            else "—"
        )
        range_pct = (
            f"{_fmt_pp(pct['range'])}（{_fmt_pp(pct['min'])}–{_fmt_pp(pct['max'])}）"
            if pct["range"] is not None
            else "—"
        )
        add(
            f"| {_method_label(method)} | {seed_cell(method, 0)} | {seed_cell(method, 1)} | "
            f"{seed_cell(method, 2)} | {mean_std_dec} | {mean_std_pct} | {range_dec} | "
            f"{range_pct} |"
        )
    add("")
    add("所有有效种子都进入统计；标准差为样本标准差（分母 n−1）。范围列括号内为最小–最大。")
    add("")
    add(
        "![测试准确率逐种子对比：MLP 与 TabM 的逐种子折线，以及三种子均值±样本标准差柱图]"
        "(accuracy_by_seed.png)"
    )
    add("")
    add(
        "图 1：测试准确率逐种子与三种子均值（误差线为样本标准差）；图片文件为同目录的 "
        "`accuracy_by_seed.png`。"
    )
    add("")
    add("### 1.3 逐种子差值与按固定规则的定级")
    add("")
    add(
        "| 种子 | MLP 测试准确率（小数） | TabM 测试准确率（小数） | "
        "d_i = TabM − MLP（百分点） | TabM 更高 | 纳入定级 |"
    )
    add("|---|---|---|---|---|---|")
    for row in comparison["seed_differences"]:
        add(
            f"| {row['seed']} | {_fmt_dec(row['mlp_test_accuracy_decimal'])} | "
            f"{_fmt_dec(row['tabm_test_accuracy_decimal'])} | {_fmt_pp(row['difference_pp'])} | "
            f"{'是' if row['tabm_higher'] else '否'} | "
            f"{'是' if row['counted_for_grading'] else '否'} |"
        )
    add("")
    D_text = _fmt_pp(grading.get("D_pp"))
    add(
        f"`D = mean(d_i) = {D_text}` 个百分点；`W = {grading.get('W')}/3`"
        f"（TabM 更高的种子数）。**定级：{grading['grade_zh']}**"
        f"（`{grading['grade']}`；{grading['rule_zh']}）。"
    )
    add("")
    add(
        "“支持 / 部分支持 / 不支持 / 证据不足”是对“本机上 TabM 平均测试准确率是否高于 MLP、"
        "高得是否超过事先约定的工程门槛”的判定，**不是显著性检验，也不是统计显著的证明**；"
        "四个等级的完整含义与精确规则见第 3 节。"
    )
    if grading.get("evidence_issues"):
        add("")
        add("定级为证据不足的原因：")
        for issue in grading["evidence_issues"]:
            add(f"- {issue}")
    add("")
    add("### 1.4 效率代价：参数量与端到端墙钟")
    add("")
    add(
        "| 方法 | 参数量（seed 0 / 1 / 2） | 端到端墙钟逐次 s（seed 0 / 1 / 2） | "
        "端到端墙钟中位数 s | 官方 report.time 逐次（旁证） | report.time 中位数 s（旁证） |"
    )
    add("|---|---|---|---|---|---|")
    for method in c.METHODS:
        block = methods[method]
        params = block["n_parameters"]["values"]
        params_text = " / ".join(str(value) for value in params) if params else "—"
        walls = block["wall_clock_seconds"]["values"]
        walls_text = " / ".join(f"{value:.6f}" for value in walls) if walls else "—"
        wall_median = block["wall_clock_seconds"]["median"]
        wall_median_text = "—" if wall_median is None else f"{wall_median:.6f}"
        official = block["official_report_time_secondary"]
        official_text = " / ".join(official["values"]) if official["values"] else "—"
        official_median = official["median_seconds"]
        official_median_text = "—" if official_median is None else f"{official_median:.6f}"
        add(
            f"| {_method_label(method)} | {params_text} | {walls_text} | "
            f"{wall_median_text} | {official_text} | {official_median_text} |"
        )
    add("")
    add("参数量一致性：")
    for method in c.METHODS:
        block = methods[method]
        parameter_value = (
            block["n_parameters"]["value"]
            if block["n_parameters"]["value"] is not None
            else "不可用"
        )
        add(
            f"- {_method_label(method)}：{block['n_parameters']['note_zh']}；"
            f"实际实例化参数量 = {parameter_value}。"
        )
    add("")
    params_cmp = comparison["n_parameters"]["ratio_tabm_over_mlp"]
    wall_cmp = comparison["wall_clock"]["median_ratio_tabm_over_mlp"]
    if params_cmp is not None:
        add(
            f"- **参数量倍数（TabM ÷ MLP）** = {int(params_cmp['numerator']['value']):,} ÷ "
            f"{int(params_cmp['denominator']['value']):,} = {params_cmp['ratio']:.6f} 倍"
            f"（约 {params_cmp['ratio']:.2f} 倍；多 "
            f"{int(params_cmp['absolute_difference']):,} 个参数，"
            f"相对 MLP {params_cmp['relative_increase_percent']:+.2f}%）。"
        )
    else:
        add("- 参数量倍数不可用：有效运行不足或各方法三次运行的参数量不一致。")
    if wall_cmp is not None:
        add(
            f"- **端到端墙钟倍数（TabM 中位数 ÷ MLP 中位数）** = "
            f"{wall_cmp['numerator']['value']:.6f} s ÷ {wall_cmp['denominator']['value']:.6f} s = "
            f"{wall_cmp['ratio']:.6f} 倍（约 {wall_cmp['ratio']:.2f} 倍；中位数多 "
            f"{wall_cmp['absolute_difference']:.6f} s，相对 MLP "
            f"{wall_cmp['relative_increase_percent']:+.2f}%）。"
        )
    else:
        add("- 端到端墙钟倍数不可用：有效配对不足。")
    paired_wall = comparison["wall_clock"]["per_seed_paired"]
    if paired_wall:
        paired_text = "、".join(
            f"seed {row['seed']}：{row['tabm_over_mlp']:.6f} 倍" for row in paired_wall
        )
        add(
            f"- 逐种子配对墙钟倍数（仅描述，不是主口径）：{paired_text}。"
            "主口径是三次中位数之比，不是逐次比值的中位数或均值。"
        )
    official_cmp = comparison["official_report_time_secondary"]["median_ratio_tabm_over_mlp"]
    if official_cmp is not None:
        add(
            f"- **官方 report.time 旁证（不参与主口径与定级）**：中位数之比 = "
            f"{official_cmp['numerator']['value']:.6f} s ÷ "
            f"{official_cmp['denominator']['value']:.6f} s = "
            f"{official_cmp['ratio']:.6f} 倍；它只是入口内部 timer，边界与端到端墙钟不同。"
        )
    add("")
    add("**收益与代价（数值回答）**：")
    add("")
    add(tradeoff["answer_zh"])
    add("")
    add("![代价对比：参数量柱图，以及端到端墙钟逐次值与三次中位数](cost_comparison.png)")
    add("")
    add(
        "图 2：参数量与端到端墙钟的代价对比（墙钟点为逐次值，横线为三次中位数；"
        "`report.time` 仅另作旁证）；图片文件为同目录的 `cost_comparison.png`。"
    )
    add("")
    add("### 1.5 两套原文参考（单列，非本机结果）")
    add("")
    add("| 来源（原文侧历史参考） | MLP | TabM | 性质 |")
    add("|---|---|---|---|")
    for ref in summary["literature_references"]:
        add(
            f"| {ref['label_zh']} | {ref['mlp']['reported']} | {ref['tabm']['reported']} | "
            "原文侧参考，不是本机结果 |"
        )
    add("")
    add(
        "两套原文参考均不与本机六次结果混算、不相互混算，也不用于本机定级；"
        "本机数值只来自 `results/formal` 的六次运行。"
    )
    add("")
    add("### 1.6 逐种子测试混淆矩阵（透明性说明）")
    add("")
    if confusion["labels_used"]:
        add(
            f"真实标签来源：`{confusion['labels_source']}`（SHA-256 与固定数据清单一致）。"
            "矩阵行=真实标签，列=预测标签，列序为 [0, 1]。"
        )
        add("")
        add(
            "| run_key | TN（真0预0） | FP（真0预1） | FN（真1预0） | TP（真1预1） | "
            "正确/总数 | np.round 重算准确率（小数） | 与报告差 | 精确 0.5 平局数 |"
        )
        add("|---|---|---|---|---|---|---|---|---|")
        for row in confusion["rows"]:
            matrix = row["matrix_true_rows_pred_cols"]
            add(
                f"| {row['run_key']} | {matrix[0][0]} | {matrix[0][1]} | {matrix[1][0]} | "
                f"{matrix[1][1]} | {row['correct']}/{row['total']} | "
                f"{_fmt_dec(row['recomputed_accuracy_decimal'], 12)} | "
                f"{row['abs_difference']:.3g} | {row['exact_half_ties']['count']} |"
            )
        add("")
        add(
            "六个测试混淆矩阵均由 `Y_test.npy` 与归档预测按 `np.round` 重算，重算准确率与报告一致"
            "（差值均为 0）。混淆矩阵只作透明性说明，不新增判定门槛，也不替代准确率。"
        )
    else:
        add(
            "本次未使用本地真实标签（未找到固定标签目录、缺文件或哈希不符），"
            "因此未生成混淆矩阵；`summary.json` 中 `labels_used=false`，"
            "`confusion_matrices.csv` 只有表头。准确率与定级仍只基于归档 `report.json`/"
            "`summary.json` 及只读核验。"
        )
    add("")
    add("## 2. 适用边界与已知缺口")
    add("")
    add("### 2.1 适用边界")
    add("")
    add(
        "- 结论只限：本固定划分（官方 `classif-num-medium-0-wine`，测试 537 条）、"
        "本配置（官方调参的普通 MLP 与普通 TabM）、本机条件（Windows 11、Python 3.12.4、"
        "torch 2.2.0+cu118、NVIDIA GeForce RTX 4060 Laptop GPU 8 GB）、"
        "预先固定的 3 个种子（0、1、2）。"
    )
    add(
        "- 不做显著性检验；不把 6 次运行或三个种子说成统计显著，不把本次均值优势说成"
        "稳定、普遍的优势，也不把任何结果说成否定整篇论文或全部效率主张。"
    )
    add(
        "- 效率结论只是在同机、同设备、同计时方式下各正式运行一次的端到端墙钟；每次只有"
        "一次运行，墙钟可能受机器负载影响，不应外推为与硬件无关的常数，也不预设 TabM "
        "更快或更优。"
    )
    add(
        "- 两套原文参考（Table 19 与作者 15 种子旧报告）与本机结果不是同一批实验，"
        "样本量、随机性与计时环境不同；只并排展示，不混算、不据此改写本机定级。"
    )
    add(
        "- 本证据包不是完整研究报告，不包含报告正文、PDF 或演示文稿；不重训、不新增种子、"
        "不改 `results/formal` 原始证据、manifest 或 verification。"
    )
    add("")
    add("### 2.2 已知缺口")
    add("")
    add(
        "- 仅三个预先固定的种子，无法估计更广种子分布下的不确定性；按固定规则不新增种子、"
        "不做显著性检验。"
    )
    add(
        "- 每次仅一次正式运行，没有重复计时；耗时主口径只依赖 `record.json` 的端到端墙钟，"
        "没有纯训练阶段耗时拆分（如需报告须另起名称与边界）。"
    )
    add("- 本地 Wine 数据不入 Git；没有固定标签时只能重跑 archive-only 分析，混淆矩阵列留空。")
    add(
        "- 辅助产物（TabM 官方 head-selection 目录、TensorBoard events、checkpoint）不归档，"
        "不纳入本分析。"
    )
    add("")
    add("## 3. 口径说明：这些数字怎么来的")
    add("")
    add(
        "- **唯一本机结果来源**：`results/formal/runs/<method>-seed-<n>/` 的六份归档。"
        "逐次测试准确率取 `report.json` 的 `metrics.test.accuracy`，并与 `summary.json` 的 "
        "`scores.test` 核对一致；参数量取 `report.json`/`summary.json` 的 `n_parameters`；"
        "端到端墙钟取 `record.json` 的 `wall_clock_seconds`。"
    )
    add(
        "- **准确率**：固定测试划分（537 条）上的二分类准确率，越大越好；同时给小数与百分点"
        "（百分点 = 小数 × 100）。"
    )
    add(
        "- **逐方法统计**：三种子逐次值、算术均值、样本标准差（分母 n−1）、最小值、最大值"
        "与范围（最大值−最小值）；不得只报最好一次。小数口径与百分点口径分别列出。"
    )
    add(
        "- **“支持 / 部分支持 / 不支持 / 证据不足”是什么意思**：它们是对一个具体问题的白话"
        "工程判定——“在**本机**、这套固定配置和种子 0、1、2 下，TabM 的平均测试准确率是否"
        "高于 MLP，而且高得超过事先约定的门槛？”四个等级按事先约定的规则给出，不是显著性"
        "检验，不表示“统计上显著更好”，也不代表在别的数据、配置、机器或种子上同样成立。"
    )
    add(
        "- **定级规则（精确表述）**：只用种子 0、1、2。`d_i = Acc_TabM(i) − Acc_MLP(i)`"
        "（百分点）；`D` 为三个 `d_i` 的算术平均；`W` 为 TabM 准确率严格更高的种子数。"
        "支持 = `D ≥ 0.65` 个百分点且 `W ≥ 2`（既要有一定幅度的平均优势，也要至少两个种子"
        "同向）；部分支持 = `D > 0` 但不满足上条（平均略高，但幅度或同向种子数不够）；"
        "不支持 = 证据有效且 `D ≤ 0`；证据不足 = 有效运行不齐、协议破坏或关键记录缺失，"
        "此时不下方法优劣结论。判定前为避免二进制浮点误差，`D` 四舍五入到 9 位小数"
        "（1e-9 个百分点）。不做显著性检验，不用辅助指标改级，不新增种子。"
    )
    add(
        "- **参数与耗时倍数**：分子均为 TabM，分母均为 MLP。参数量倍数 = TabM 参数量 ÷ "
        "MLP 参数量（各方法三次运行应一致；不一致时不作单一倍数解释）。耗时主口径只使用 "
        "`record.json` 的端到端墙钟 `wall_clock_seconds`：逐次列出，并以三次中位数之比作为"
        "主倍数（TabM 中位数 ÷ MLP 中位数）；逐种子配对倍数仅作描述，不是主口径。"
    )
    add(
        "- **墙钟边界**：`time.perf_counter()` 单调计时，从调用 `Popen` 前一刻开始，到 "
        "`wait()` 返回后一刻结束；覆盖解释器启动、导入、数据加载、完整训练、每轮验证、早停、"
        "最佳 checkpoint 重载、收尾评测、TabM 官方 head-selection（若执行）和写出完成标记；"
        "不含安装、下载、人工操作、配置快照或事后核验/汇总/绘图。"
    )
    add(
        "- **官方 `report.time` 旁证**：它是官方入口内部 timer，仅另名单列作旁证，"
        "不参与主口径耗时倍数，也不参与定级；不得与端到端墙钟混用或互相替代。"
    )
    add(
        "- **混淆矩阵**：只用测试划分；取本地固定 `Y_test.npy` 与归档 `predictions.npz` 的 "
        "`test` 概率，按官方 `np.round` 口径得到预测标签后计数（NumPy 银行家舍入，精确 0.5 "
        "判为类 0）。它只作透明性说明，不新增判定门槛，不替代准确率。"
    )
    add(
        "- **原文参考**：论文附录 Table 19 与作者同划分 15 种子旧报告两套值单列，均属原文侧"
        "历史参考，不是本机结果，不混算、不只挑一套、不用于定级。"
    )
    add("")
    add("## 4. 输出清单")
    add("")
    add("| 文件 | 内容 |")
    add("|---|---|")
    add(
        "| `summary.json` | 机器可读的完整汇总：逐次与逐方法统计、逐种子差值、D/W/定级、"
        "参数量、端到端墙钟、`report.time` 旁证、两套原文参考、混淆矩阵与证据有效性。 |"
    )
    add(
        "| `summary_runs.csv` | 六次运行逐次明细（测试准确率小数/百分点、参数量、墙钟、"
        "官方 timer、混淆矩阵计数；无效运行留空）。 |"
    )
    add(
        "| `summary_methods.csv` | 两种方法的逐方法统计（均值、样本标准差、范围、中位数等，"
        "小数与百分点两套）。 |"
    )
    add(
        "| `seed_differences.csv` | 逐种子 MLP/TabM 准确率与差值 d_i（小数与百分点）、"
        "TabM 是否更高、是否纳入定级。 |"
    )
    add(
        "| `confusion_matrices.csv` | 逐种子测试混淆矩阵（TN/FP/FN/TP）与 np.round 重算准确率；"
        "无标签时只有表头。 |"
    )
    add(
        "| `accuracy_by_seed.png` | 测试准确率逐种子折线 + 三种子均值±样本标准差柱图"
        "（见 1.2 嵌图）。 |"
    )
    add(
        "| `cost_comparison.png` | 代价对比：参数量柱图；端到端墙钟逐次点与三次中位数"
        "（见 1.4 嵌图）。 |"
    )
    add("| `README.md` | 本文件，由脚本生成。 |")
    add("")
    add("## 5. 重算、试跑与复核（会改写生成物，先读提醒）")
    add("")
    add(
        "**先提醒：本目录是生成物，默认的 `python -m dataforge analyze` 会整体重写 "
        "`results/analysis/` 中的 8 个文件（包括本 README、JSON/CSV 与两张 PNG）。只想看结果"
        "不要运行；要核验、试跑或修改分析，请用 `--output-dir` 把结果写到临时或其他目录，"
        "不要覆盖已提交证据包。** 例如下面统一写到被忽略的 `.work\\dataforge\\analysis-try`；"
        "确认无误后，再由维护者决定是否更新 `results/analysis/` 中已提交的版本。"
    )
    add("")
    add(
        "**开始条件**：在仓库根执行；系统 Python ≥ 3.11（本机为 3.12.4），已安装 numpy 与 "
        "matplotlib（仅画图用到），并先设置 `PYTHONPATH`。分析不训练、不需要 `.venv` 或 GPU、"
        "不联网、不安装新包。缺少 numpy 时命令在导入阶段就会失败；缺少 matplotlib 时会在"
        "生成图的步骤失败；训练环境锁 `requirements.lock.txt` 不参与这里的分析。可先运行 "
        "[`docs/guide.md`](../../docs/guide.md) 的“只读自检”命令确认这些工具是否存在；"
        "本仓库不提供从零安装教程。"
    )
    add("")
    add(
        "**干净克隆里没有数据标签时**：`Y_*.npy` 不入 Git。若还没有按 "
        "[`docs/guide.md`](../../docs/guide.md) 的“数据准备与校验”准备固定数据，直接运行"
        "默认的 `python -m dataforge analyze` 会用 archive-only 版本整体覆盖 `results/analysis/`："
        "准确率、效率与定级仍可从归档报告生成（退出码 0），但 `confusion_matrices.csv` 只有表头、"
        "`summary.json` 中逐种子混淆矩阵为空，生成的证据包（至少 `summary.json`、"
        "`confusion_matrices.csv` 与本 `README.md`）因此**与已提交的完整版不同**。这是预期的"
        "降级，不是运行失败，也不应手工改回；只想看结果或现场核验时不要运行默认命令。"
    )
    add("")
    add(
        "**要与已提交版本一致**：先按 [`docs/guide.md`](../../docs/guide.md) 的“数据准备与校验”"
        "把固定数据准备到默认路径 `third_party/tabm/paper/data/classif-num-medium-0-wine`"
        "（其中含 `Y_train.npy`、`Y_val.npy`、`Y_test.npy`），核对这个路径后运行 `analyze`；"
        "脚本会自动发现并校验三份标签的 SHA-256，通过后使用 `archive+labels` 模式。也可以显式"
        "用 `--labels-dir` 指向该目录；显式指定的目录缺失或哈希不符会报错（非零退出），自动"
        "发现失败则退回 archive-only。"
    )
    add("")
    add("```powershell")
    add('$env:PYTHONPATH = "src"')
    add("")
    add("# 推荐：只读 results/formal，把完整分析（有本地固定标签时为 archive+labels）写到临时目录")
    add("python -m dataforge analyze --output-dir .work\\dataforge\\analysis-try")
    add("")
    add("# 可选：显式指定标签目录（先按 docs/guide.md 的“数据准备与校验”准备；目录必须是固定版本）")
    add(
        "python -m dataforge analyze --labels-dir "
        "third_party\\tabm\\paper\\data\\classif-num-medium-0-wine "
        "--output-dir .work\\dataforge\\analysis-try"
    )
    add("")
    add("# 只复核原始归档（与 analyze 内部的只读核验相同；不写文件）")
    add(
        "python -m dataforge verify --labels-dir "
        "third_party\\tabm\\paper\\data\\classif-num-medium-0-wine"
    )
    add("")
    add(
        "# 只有按 docs/guide.md 的“正式复跑”在本机重跑过六次之后才有意义；"
        "核验复跑的说明见 results/repro/README.md"
    )
    add("python -m dataforge verify-rerun")
    add("")
    add("# 贡献代码时运行：代码风格检查与测试（需要系统已有的 ruff、pytest）")
    add("ruff check .")
    add("ruff format --check .")
    add("pytest -q")
    add("```")
    add("")
    add(
        "- **`analyze` 会写什么、成功看什么**：在统计前先调用既有只读核验（有固定标签时为 "
        "`archive+labels`，否则为 `archive-only`），然后只向 `--output-dir` 指定的目录写入 8 个"
        "文件（`summary.json`、4 个 CSV、2 张 PNG、`README.md`）。成功标志是退出码 0，并打印 "
        "`Analysis written: <目录> (8 files); evidence 6/6 valid (<模式>)`；证据无效（例如有效"
        "运行不齐）时退出码 1，但仍会写出证据包，定级为“证据不足”。下一步：打开输出目录的 "
        "`README.md` 阅读结果；不要用试跑输出直接覆盖已提交版本。"
    )
    add(
        "- 同一输入与同一环境下重复运行应得到字节一致的产物；Python 版本、numpy/matplotlib "
        "版本或机器不同可能改变浮点末位或 PNG 字节，但数值口径不变。"
    )
    add(
        "- 输出目录不能是仓库根、`results/formal` 或 `results/formal` 的祖先目录，脚本拒绝"
        "覆盖原始证据。`verify` 只读，成功时打印 `RESULT: PASS (all six valid)` 并退出 0；"
        "`verify-rerun` 的用法、成功含义与墙钟差异说明见 [`docs/guide.md`](../../docs/guide.md) "
        "的“只读核验新复跑”和 `results/repro/README.md`。这两个核验入口都不训练、不改写原始"
        "归档或分析产物。"
    )
    add("")
    add("---")
    add(
        f"生成信息：`{summary['kind']}` v{summary['analysis_version']}，"
        f"由 `{summary['generated_by']}` 生成；输入为 `{inputs['formal_archive']}`，"
        f"标签目录为 `{inputs['labels_dir'] or '未使用'}`。"
    )
    return "\n".join(lines)


def _build_summary(
    *,
    root: Path,
    formal_dir: Path,
    labels_path: Path | None,
    label_warnings: list[str],
    verification: dict[str, Any],
) -> dict[str, Any]:
    verification = _condensed_verification(verification)
    verification_runs = {run["key"]: run for run in verification["runs"]}

    labels_test: np.ndarray | None = None
    if labels_path is not None:
        labels_test = np.asarray(np.load(labels_path / "Y_test.npy"))
        expected_shape = (c.SPLIT_SIZES["test"],)
        if labels_test.shape != expected_shape or not set(np.unique(labels_test).tolist()) <= {
            0,
            1,
        }:
            raise ValueError("Y_test.npy does not look like the frozen binary test labels")
        if sha256_file(labels_path / "Y_test.npy") != c.DATASET_FILES["Y_test.npy"]["sha256"]:
            raise ValueError("Y_test.npy does not match the frozen dataset SHA-256")

    runs: list[dict[str, Any]] = []
    usable: dict[str, dict[int, dict[str, Any]]] = {method: {} for method in c.METHODS}
    for method, seed in c.FORMAL_ORDER:
        key = c.run_key(method, seed)
        check = verification_runs.get(key)
        if check is None:
            entry = _empty_run(
                key, method, seed, "invalid", ["run is missing from the verification report"]
            )
        elif check.get("status") != "valid":
            failed = ", ".join(check.get("checks_failed", [])) or "verification failed"
            entry = _empty_run(key, method, seed, "invalid", [f"verification failed: {failed}"])
        else:
            try:
                entry = _read_run(formal_dir, key, method, seed, labels_test)
            except Exception as error:  # noqa: BLE001 - keep the evidence package reproducible
                entry = _empty_run(
                    key,
                    method,
                    seed,
                    "invalid",
                    [f"could not read analysis inputs: {type(error).__name__}: {error}"],
                )
        runs.append(entry)
        if entry["status"] == "valid":
            usable[method][seed] = entry

    issues: list[str] = []
    if verification.get("error"):
        issues.append(f"verification error: {verification['error']}")
    archive_failures = verification.get("archive_failures", {})
    for name in verification.get("archive_checks_failed", []):
        detail = archive_failures.get(name, "")
        issues.append(f"archive check failed: {name}" + (f": {detail}" if detail else ""))
    for run in runs:
        if run["status"] != "valid":
            issues.append(f"{run['run_key']}: " + "; ".join(run["issues"]))
    evidence_valid = bool(
        verification.get("all_valid")
        and verification.get("all_six_valid")
        and len(runs) == len(c.RUN_KEYS)
        and all(run["status"] == "valid" for run in runs)
    )

    methods: dict[str, Any] = {}
    for method in c.METHODS:
        entries = [usable[method][seed] for seed in c.SEEDS if seed in usable[method]]
        entries.sort(key=lambda item: item["seed"])
        accuracies = [entry["test_accuracy_decimal"] for entry in entries]
        params = [entry["n_parameters"] for entry in entries]
        walls = [entry["wall_clock_seconds"] for entry in entries]
        official_seconds = [entry["official_report_time_secondary"]["seconds"] for entry in entries]
        consistent = len(set(params)) == 1 if params else None
        if consistent:
            param_note = "三次运行一致"
        elif params:
            param_note = f"三次运行不一致：{params}；不作单一参数量倍数解释"
        else:
            param_note = "无有效运行，参数量不可用"
        methods[method] = {
            "n_valid_runs": len(entries),
            "seeds": [entry["seed"] for entry in entries],
            "test_accuracy": {
                "decimal": summarize_values(accuracies),
                "percent": summarize_values([value * 100.0 for value in accuracies]),
            },
            "n_parameters": {
                "values": params,
                "consistent": consistent,
                "value": params[0] if consistent else None,
                "note_zh": param_note,
            },
            "wall_clock_seconds": summarize_values(walls, include_median=True),
            "official_report_time_secondary": {
                "values": [entry["official_report_time_secondary"]["string"] for entry in entries],
                "seconds": official_seconds,
                "median_seconds": float(statistics.median(official_seconds))
                if official_seconds
                else None,
                "role": "secondary_corroboration_only",
                "note_zh": (
                    "官方入口内部 report.time，仅作旁证，不是端到端墙钟，不参与主口径倍数或定级。"
                ),
            },
        }

    mlp_acc = {seed: entry["test_accuracy_decimal"] for seed, entry in usable["mlp"].items()}
    tabm_acc = {seed: entry["test_accuracy_decimal"] for seed, entry in usable["tabm"].items()}
    differences, D_pp, W = seed_differences(mlp_acc, tabm_acc)
    counted = {row["seed"] for row in differences}
    for row in differences:
        row["counted_for_grading"] = evidence_valid and row["seed"] in counted

    mlp_params = methods["mlp"]["n_parameters"]["value"]
    tabm_params = methods["tabm"]["n_parameters"]["value"]
    parameter_ratio = _ratio_block(
        tabm_params,
        mlp_params,
        {"method": "tabm", "statistic": "n_parameters", "value": tabm_params},
        {"method": "mlp", "statistic": "n_parameters", "value": mlp_params},
    )
    mlp_wall = methods["mlp"]["wall_clock_seconds"]["median"]
    tabm_wall = methods["tabm"]["wall_clock_seconds"]["median"]
    wall_ratio = _ratio_block(
        tabm_wall,
        mlp_wall,
        {"method": "tabm", "statistic": "median_of_three_wall_clock_seconds", "value": tabm_wall},
        {"method": "mlp", "statistic": "median_of_three_wall_clock_seconds", "value": mlp_wall},
    )
    mlp_official = methods["mlp"]["official_report_time_secondary"]["median_seconds"]
    tabm_official = methods["tabm"]["official_report_time_secondary"]["median_seconds"]
    official_ratio = _ratio_block(
        tabm_official,
        mlp_official,
        {"method": "tabm", "statistic": "median_report_time_seconds", "value": tabm_official},
        {"method": "mlp", "statistic": "median_report_time_seconds", "value": mlp_official},
    )
    paired_wall: list[dict[str, Any]] = []
    for seed in c.SEEDS:
        if seed not in usable["mlp"] or seed not in usable["tabm"]:
            continue
        mlp_seconds = usable["mlp"][seed]["wall_clock_seconds"]
        tabm_seconds = usable["tabm"][seed]["wall_clock_seconds"]
        paired_wall.append(
            {
                "seed": seed,
                "mlp_wall_clock_seconds": mlp_seconds,
                "tabm_wall_clock_seconds": tabm_seconds,
                "tabm_over_mlp": tabm_seconds / mlp_seconds,
                "tabm_slower": tabm_seconds > mlp_seconds,
                "tabm_faster": tabm_seconds < mlp_seconds,
                "tabm_tied": tabm_seconds == mlp_seconds,
            }
        )

    grading = grade_result(D_pp, W, evidence_valid, n_paired_seeds=len(differences))
    grading.update(
        {
            "uses_seeds": list(c.SEEDS),
            "D_pp": D_pp,
            "W": W,
            "evidence_issues": issues,
            "no_significance_test": True,
            "auxiliary_metrics_used": False,
            "new_seeds_added": False,
            "scope_zh": (
                "仅限本固定划分、本配置、本机条件与种子 0/1/2；不外推到论文其他数据集或主张。"
            ),
        }
    )

    tradeoff = _build_tradeoff(
        evidence_valid=evidence_valid,
        D_pp=D_pp,
        W=W,
        n_paired=len(differences),
        grading=grading,
        parameter_ratio=parameter_ratio,
        wall_ratio=wall_ratio,
        paired_wall=paired_wall,
    )

    confusion_rows = []
    for run in runs:
        matrix = run["test_confusion_matrix"]
        if matrix is None:
            continue
        confusion_rows.append(
            {
                "run_key": run["run_key"],
                "method": run["method"],
                "seed": run["seed"],
                "matrix_true_rows_pred_cols": matrix["matrix_true_rows_pred_cols"],
                "correct": matrix["correct"],
                "total": run["test_count"],
                "recomputed_accuracy_decimal": matrix["recomputed_accuracy_decimal"],
                "reported_accuracy_decimal": matrix["reported_accuracy_decimal"],
                "abs_difference": matrix["abs_difference"],
                "exact_half_ties": matrix["exact_half_ties"],
            }
        )

    manifest_path = root / c.ARCHIVE_MANIFEST
    verification_path = root / c.ARCHIVE_VERIFICATION
    summary: dict[str, Any] = {
        "kind": ANALYSIS_KIND,
        "analysis_version": ANALYSIS_VERSION,
        "generated_by": "python -m dataforge analyze",
        "scope_zh": (
            "只读汇总 results/formal 的六次正式原始证据；不训练、不新增种子、不改原始证据；"
            "不是课程报告正文。"
        ),
        "inputs": {
            "formal_archive": c.ARCHIVE_DIR,
            "manifest": c.ARCHIVE_MANIFEST,
            "manifest_sha256": sha256_file(manifest_path) if manifest_path.is_file() else None,
            "verification_record": c.ARCHIVE_VERIFICATION,
            "verification_record_sha256": (
                sha256_file(verification_path) if verification_path.is_file() else None
            ),
            "labels_dir": _display_path(labels_path, root) if labels_path is not None else None,
            "labels_used": labels_path is not None,
            "label_warnings": label_warnings,
            "run_files_used": [
                "report.json",
                "summary.json",
                "record.json",
                "predictions.npz",
            ],
        },
        "protocol": {
            "dataset": c.DATASET_NAME,
            "methods": list(c.METHODS),
            "seeds": list(c.SEEDS),
            "order": list(c.RUN_KEYS),
            "expected_runs": len(c.RUN_KEYS),
            "primary_metric": "test accuracy on the frozen 537-row test split",
            "mean": "arithmetic mean over the valid seeds",
            "sample_std": "sample standard deviation with denominator n-1 (ddof=1)",
            "range": "max minus min over the valid seeds",
            "percentage_points": "percentage point = decimal accuracy * 100",
            "seed_difference": "d_i = Acc_TabM(i) - Acc_MLP(i) in percentage points",
            "D": "arithmetic mean of d_i over the paired seeds 0, 1, 2",
            "W": "number of seeds with Acc_TabM(i) > Acc_MLP(i) strictly",
            "grading_rule_zh": (
                "支持：D≥0.65 且 W≥2；部分支持：D>0 但不满足上条；"
                "不支持：证据有效且 D≤0；证据不足：有效运行不齐/协议破坏/关键记录缺失"
            ),
            "D_pp_decision_rounding_decimals": DECISION_DECIMALS,
            "wall_clock_timer": c.WALL_TIMER_DESCRIPTION,
            "wall_clock_scope": c.WALL_TIMER_SCOPE,
            "wall_clock_primary_source": "record.json wall_clock_seconds",
            "official_report_time_role": (
                "secondary_corroboration_only; never mixed with or substituted for wall clock"
            ),
            "literature_references_are_separate": True,
            "significance_test_performed": False,
        },
        "evidence_validity": {
            "all_valid": evidence_valid,
            "all_six_valid": bool(verification.get("all_six_valid")),
            "runs_expected": len(c.RUN_KEYS),
            "runs_checked": verification.get("runs_checked", 0),
            "valid_runs": sum(1 for run in runs if run["status"] == "valid"),
            "verification_mode": verification.get("mode"),
            "archive_checks_passed": verification.get("archive_checks_passed"),
            "archive_checks_total": verification.get("archive_checks_total"),
            "verification": verification,
            "label_warnings": label_warnings,
            "issues": issues,
        },
        "runs": runs,
        "methods": methods,
        "comparison": {
            "seed_differences": differences,
            "D_pp": D_pp,
            "D_pp_for_decision": grading["D_pp_for_decision"],
            "W": W,
            "n_paired_seeds": len(differences),
            "n_parameters": {
                "ratio_tabm_over_mlp": parameter_ratio,
                "note_zh": "分子 TabM 参数量 ÷ 分母 MLP 参数量；仅在两边三次均一致时给出。",
            },
            "wall_clock": {
                "primary_basis": "median of the three record.json wall_clock_seconds per method",
                "median_ratio_tabm_over_mlp": wall_ratio,
                "per_seed_paired": paired_wall,
                "note_zh": (
                    "主耗时倍数为中位数之比（分子 TabM 中位数 ÷ 分母 MLP 中位数）；"
                    "逐种子配对倍数仅作描述。"
                ),
            },
            "official_report_time_secondary": {
                "role": "secondary_corroboration_only",
                "median_ratio_tabm_over_mlp": official_ratio,
                "note_zh": "官方 report.time 旁证，不参与主口径耗时倍数与定级。",
            },
        },
        "grading": grading,
        "tradeoff": tradeoff,
        "literature_references": [dict(reference) for reference in LITERATURE_REFERENCES],
        "confusion_matrices": {
            "labels_used": labels_path is not None,
            "labels_source": _display_path(labels_path, root) if labels_path is not None else None,
            "rule": c.PROBABILITY_RULE,
            "note_zh": CONFUSION_NOTE_ZH,
            "rows": confusion_rows,
        },
        "outputs": list(OUTPUT_FILES),
    }
    return summary


def _write_tables(output_dir: Path, summary: dict[str, Any]) -> None:
    runs = summary["runs"]
    _write_csv(
        output_dir / OUTPUT_RUNS_CSV,
        [
            "run_key",
            "method",
            "seed",
            "evidence_status",
            "test_accuracy_decimal",
            "test_accuracy_percent",
            "correct_test",
            "total_test",
            "n_parameters",
            "wall_clock_seconds",
            "official_report_time_secondary_string",
            "official_report_time_secondary_seconds",
            "test_tn",
            "test_fp",
            "test_fn",
            "test_tp",
            "issues",
        ],
        [
            [
                run["run_key"],
                run["method"],
                run["seed"],
                run["status"],
                run["test_accuracy_decimal"],
                run["test_accuracy_percent"],
                run["correct_test"],
                run["test_count"],
                run["n_parameters"],
                run["wall_clock_seconds"],
                run["official_report_time_secondary"]["string"],
                run["official_report_time_secondary"]["seconds"],
                None
                if run["test_confusion_matrix"] is None
                else run["test_confusion_matrix"]["matrix_true_rows_pred_cols"][0][0],
                None
                if run["test_confusion_matrix"] is None
                else run["test_confusion_matrix"]["matrix_true_rows_pred_cols"][0][1],
                None
                if run["test_confusion_matrix"] is None
                else run["test_confusion_matrix"]["matrix_true_rows_pred_cols"][1][0],
                None
                if run["test_confusion_matrix"] is None
                else run["test_confusion_matrix"]["matrix_true_rows_pred_cols"][1][1],
                "; ".join(run["issues"]),
            ]
            for run in runs
        ],
    )
    methods = summary["methods"]
    method_rows = []
    for method in c.METHODS:
        block = methods[method]
        dec = block["test_accuracy"]["decimal"]
        pct = block["test_accuracy"]["percent"]
        wall = block["wall_clock_seconds"]
        official = block["official_report_time_secondary"]
        method_rows.append(
            [
                method,
                block["n_valid_runs"],
                ";".join(str(seed) for seed in block["seeds"]),
                dec["mean"],
                dec["sample_std"],
                dec["min"],
                dec["max"],
                dec["range"],
                pct["mean"],
                pct["sample_std"],
                pct["min"],
                pct["max"],
                pct["range"],
                block["n_parameters"]["value"],
                block["n_parameters"]["consistent"],
                wall["median"],
                wall["min"],
                wall["max"],
                official["median_seconds"],
            ]
        )
    _write_csv(
        output_dir / OUTPUT_METHODS_CSV,
        [
            "method",
            "n_valid_runs",
            "seeds",
            "accuracy_mean_decimal",
            "accuracy_sample_std_decimal",
            "accuracy_min_decimal",
            "accuracy_max_decimal",
            "accuracy_range_decimal",
            "accuracy_mean_percent",
            "accuracy_sample_std_percent",
            "accuracy_min_percent",
            "accuracy_max_percent",
            "accuracy_range_percent",
            "n_parameters",
            "parameters_consistent",
            "wall_clock_median_seconds",
            "wall_clock_min_seconds",
            "wall_clock_max_seconds",
            "official_report_time_secondary_median_seconds",
        ],
        method_rows,
    )
    _write_csv(
        output_dir / OUTPUT_DIFFERENCES_CSV,
        [
            "seed",
            "mlp_test_accuracy_decimal",
            "tabm_test_accuracy_decimal",
            "difference_decimal",
            "difference_pp",
            "tabm_higher",
            "tie",
            "counted_for_grading",
        ],
        [
            [
                row["seed"],
                row["mlp_test_accuracy_decimal"],
                row["tabm_test_accuracy_decimal"],
                row["difference_decimal"],
                row["difference_pp"],
                row["tabm_higher"],
                row["tie"],
                row["counted_for_grading"],
            ]
            for row in summary["comparison"]["seed_differences"]
        ],
    )
    _write_csv(
        output_dir / OUTPUT_CONFUSION_CSV,
        [
            "run_key",
            "method",
            "seed",
            "true_0_pred_0",
            "true_0_pred_1",
            "true_1_pred_0",
            "true_1_pred_1",
            "correct",
            "total",
            "recomputed_accuracy_decimal",
            "reported_accuracy_decimal",
            "abs_difference",
            "exact_half_tie_count",
        ],
        [
            [
                row["run_key"],
                row["method"],
                row["seed"],
                row["matrix_true_rows_pred_cols"][0][0],
                row["matrix_true_rows_pred_cols"][0][1],
                row["matrix_true_rows_pred_cols"][1][0],
                row["matrix_true_rows_pred_cols"][1][1],
                row["correct"],
                row["total"],
                row["recomputed_accuracy_decimal"],
                row["reported_accuracy_decimal"],
                row["abs_difference"],
                row["exact_half_ties"]["count"],
            ]
            for row in summary["confusion_matrices"]["rows"]
        ],
    )


def run_analysis(
    root: Path | str = c.REPO_ROOT,
    labels_dir: Path | str | None = None,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Analyze the six archived formal runs and write ``results/analysis``."""

    root_path = Path(root).resolve()
    formal_dir = root_path / c.ARCHIVE_DIR
    out = _resolve_output_dir(root_path, output_dir)
    labels_path, label_warnings = _resolve_labels(root_path, labels_dir)
    verification = _safe_verify(root_path, labels_path)
    summary = _build_summary(
        root=root_path,
        formal_dir=formal_dir,
        labels_path=labels_path,
        label_warnings=label_warnings,
        verification=verification,
    )
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / OUTPUT_SUMMARY_JSON, summary)
    _write_tables(out, summary)
    _save_accuracy_figure(out / OUTPUT_ACCURACY_FIGURE, summary)
    _save_cost_figure(out / OUTPUT_COST_FIGURE, summary)
    (out / OUTPUT_README).write_text(_render_readme(summary), encoding="utf-8", newline="\n")
    return summary
