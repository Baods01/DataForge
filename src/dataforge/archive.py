"""Build the repository-relative formal evidence archive from the original site.

This is a maintainer tool. It reads the untouched working site under ``.work``
and writes a new archive directory; it never edits the site or an existing
archive. Raw evidence files are copied byte-for-byte. The wrapper record is a
normalized copy whose path fields are repository-relative and whose timing,
exit-code and hash fields are unchanged.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

from . import constants as c
from .integrity import (
    file_record,
    load_json,
    normalize_repo_path,
    parse_timer,
    sha256_bytes,
    write_json,
)
from .metrics import recompute_split
from .provenance import lock_digests


def _require(condition: Any, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _normalize_command(command: list[str], repo: Path) -> list[str]:
    return [normalize_repo_path(part, repo) for part in command]


def _normalize_record(
    raw: dict[str, Any], key: str, method: str, seed: int, repo: Path
) -> dict[str, Any]:
    """Return a repository-relative copy of one original wrapper record."""

    record = dict(raw)
    record["cwd"] = normalize_repo_path(raw["cwd"], repo)
    record["python_executable"] = normalize_repo_path(raw["python_executable"], repo)
    command = _normalize_command(raw["command"], repo)
    record["command"] = command
    record["command_line"] = subprocess.list2cmdline(command)
    record["output_path"] = normalize_repo_path(raw["output_path"], repo)
    record["parent_dirs_created"] = [
        normalize_repo_path(path, repo) for path in raw["parent_dirs_created"]
    ]
    record["expected_official_head_selection_dirs"] = [
        normalize_repo_path(path, repo) for path in raw["expected_official_head_selection_dirs"]
    ]
    config = dict(raw["config"])
    config["official_path"] = normalize_repo_path(raw["config"]["official_path"], repo)
    # The byte-identical snapshot now lives in the repository's configs/ dir.
    config["snapshot_path"] = f"configs/{key}.toml"
    record["config"] = config
    # Logs are archived under results/formal; the originals stay in .work.
    record["stdout_path"] = f"{c.ARCHIVE_DIR}/runs/{key}/stdout.log"
    record["stderr_path"] = f"{c.ARCHIVE_DIR}/runs/{key}/stderr.log"
    record.setdefault("run_key", key)
    record["method"] = method
    record["seed"] = seed
    return record


def _validate_preflight(preflight: dict[str, Any], repo: Path) -> None:
    _require(preflight["runtime"]["device_names"] == [c.RECORDED_GPU], "unexpected GPU")
    _require(
        preflight["model_py_sha256"] == c.EXPECTED_MODEL_SHA256,
        "preflight model.py hash mismatch",
    )
    _require(
        preflight["env"]["pip_freeze_all_sha256"] == c.LOCK_SHA256_LF,
        "preflight lock hash (LF-normalized) mismatch",
    )
    digests = lock_digests(repo / c.LOCK_FILE)
    _require(digests["sha256_raw"] == c.LOCK_SHA256_RAW, "repository lock raw hash mismatch")
    _require(digests["sha256_lf"] == c.LOCK_SHA256_LF, "repository lock LF hash mismatch")
    for key in c.RUN_KEYS:
        _require(
            preflight["configs"][key]["sha256"] == c.FORMAL_CONFIG_SHA256[key],
            f"preflight config hash mismatch: {key}",
        )
    _require(
        {name: spec["sha256"] for name, spec in preflight["data"].items()}
        == {name: spec["sha256"] for name, spec in c.DATASET_FILES.items()},
        "preflight dataset file hashes mismatch",
    )
    _require(
        preflight["cache"].get(c.CACHE_NAME, {}).get("sha256") == c.CACHE_SHA256,
        "preflight cache hash mismatch",
    )


def _manifest_header(preflight: dict[str, Any], repo: Path, preflight_sha: str) -> dict[str, Any]:
    locks = lock_digests(repo / c.LOCK_FILE)
    runtime = preflight["runtime"]
    return {
        "manifest_version": 1,
        "kind": "dataforge.formal-archive",
        "purpose": (
            "Raw per-run evidence archive for the six formal runs: repository-relative "
            "pointers, hashes, timing and verification records only; no cross-method "
            "comparison, no grading and no analysis."
        ),
        "upstream": {
            "repository": c.UPSTREAM_REPOSITORY,
            "commit": c.UPSTREAM_COMMIT,
            "license": c.UPSTREAM_LICENSE,
            "archive_url": c.UPSTREAM_ARCHIVE_URL,
            "archive_sha256": c.UPSTREAM_ARCHIVE_SHA256,
            "archive_bytes": c.UPSTREAM_ARCHIVE_BYTES,
            "model_py_sha256": c.EXPECTED_MODEL_SHA256,
        },
        "order": list(c.RUN_KEYS),
        "planned_runs": 6,
        "protocol": {
            "dataset": c.DATASET_NAME,
            "methods": list(c.METHODS),
            "seeds": list(c.SEEDS),
            "binary_positive_rule": c.PROBABILITY_RULE,
            "wall_clock_timer": c.WALL_TIMER_DESCRIPTION,
            "wall_clock_scope": c.WALL_TIMER_SCOPE,
            "splits": {
                split: {"rows": c.SPLIT_SIZES[split], "class_counts": list(counts)}
                for split, counts in c.SPLIT_CLASS_COUNTS.items()
            },
        },
        "frozen": {
            "requirements_lock": {
                "path": c.LOCK_FILE,
                "bytes": locks["bytes"],
                "lines": locks["lines"],
                "sha256_raw": locks["sha256_raw"],
                "sha256_lf": locks["sha256_lf"],
            },
            "dataset": {
                "name": c.DATASET_NAME,
                "source_archive": {
                    "filename": "data.tar",
                    "bytes": c.DATA_ARCHIVE_BYTES,
                    "sha256": c.DATA_ARCHIVE_SHA256,
                    "url": c.DATA_ARCHIVE_URL,
                },
                "files": {
                    name: {"bytes": spec["bytes"], "sha256": spec["sha256"]}
                    for name, spec in c.DATASET_FILES.items()
                },
                "cache": {
                    "filename": c.CACHE_NAME,
                    "bytes": c.CACHE_BYTES,
                    "sha256": c.CACHE_SHA256,
                },
            },
            "preflight": {
                "source_path": f"{c.SITE_FORMAL_DIR}/preflight.json",
                "sha256": preflight_sha,
            },
            "runtime": {
                "python_version": runtime["python_version"],
                "platform": runtime["platform"],
                "torch": runtime["torch"],
                "torch_cuda": runtime["torch_cuda"],
                "cuda_available": runtime["cuda_available"],
                "device_names": runtime["device_names"],
                "bf16_supported": runtime["bf16_supported"],
            },
        },
        "runs": [],
        "auxiliary": {
            "note": (
                "TabM head-selection outputs are automatic official auxiliary products. "
                "They stay only in the original working site, are not archived here "
                "and are not used as main results. Plain single-head MLP skips the "
                "official head-selection branch."
            ),
            "included_in_main_results": False,
            "items": [],
            "mlp": "No head-selection sibling directories exist for the plain MLP runs.",
        },
        "provenance_note": (
            "Raw artifacts are byte-for-byte copies. record.json is a normalized copy "
            "of the original wrapper record with repository-relative paths; numeric, "
            "timing, ordering, exit-code and hash fields are unchanged."
        ),
    }


def build_archive(
    repo_root: Path | str = c.REPO_ROOT,
    site_root: Path | str | None = None,
    output_root: Path | str | None = None,
) -> dict[str, Any]:
    """Create ``results/formal`` from the untouched formal working site."""

    repo = Path(repo_root).resolve()
    site = Path(site_root).resolve() if site_root is not None else repo / ".work"
    output = Path(output_root).resolve() if output_root is not None else repo / c.ARCHIVE_DIR
    staging = output.with_name(output.name + ".partial")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing archive: {output}")
    if staging.exists():
        raise FileExistsError(f"staging directory already exists: {staging}")

    site_formal = site / "formal"
    site_paper = site / "upstream" / "tabm" / c.UPSTREAM_TREE_NAME / "paper"
    site_exp = site_paper / "exp" / c.EXPERIMENT_NAME
    preflight_path = site_formal / "preflight.json"
    preflight = load_json(preflight_path)
    preflight_sha = sha256_bytes(preflight_path.read_bytes())
    _validate_preflight(preflight, repo)
    manifest = _manifest_header(preflight, repo, preflight_sha)

    output.parent.mkdir(parents=True, exist_ok=True)
    staging.mkdir()
    try:
        for index, (method, seed) in enumerate(c.FORMAL_ORDER):
            key = c.run_key(method, seed)
            run_dir = staging / "runs" / key
            run_dir.mkdir(parents=True)
            site_run_dir = site_formal / "runs" / key
            raw_record_path = site_run_dir / "record.json"
            raw_verify_path = site_run_dir / "verify.json"
            raw_record = load_json(raw_record_path)
            raw_verify = load_json(raw_verify_path)
            _require(raw_verify["status"] == "valid", f"site verification invalid: {key}")
            _require(raw_verify["failed_checks"] == [], f"site checks failed: {key}")

            site_out = site_exp / method / f"seed-{seed}-evaluation" / "0"
            raw_files: dict[str, Any] = {}
            for name in c.RAW_ARTIFACT_NAMES:
                source = (
                    site_run_dir / name if name in {"stdout.log", "stderr.log"} else site_out / name
                )
                target = run_dir / name
                shutil.copyfile(source, target)
                record_now = file_record(target)
                if name in {"stdout.log", "stderr.log"}:
                    stream = name.split(".")[0]
                    _require(
                        record_now["sha256"] == raw_verify["log"][f"{stream}_sha256"]
                        and record_now["bytes"] == raw_verify["log"][f"{stream}_bytes"],
                        f"site log hash mismatch: {key}/{name}",
                    )
                else:
                    _require(
                        record_now["sha256"] == raw_verify["output_file_hashes"][name]["sha256"]
                        and record_now["bytes"] == raw_verify["output_file_hashes"][name]["bytes"],
                        f"site output hash mismatch: {key}/{name}",
                    )
                if name in {"stdout.log", "stderr.log"}:
                    stream = name.split(".")[0]
                    _require(
                        record_now["sha256"]
                        == raw_record["post_exit_observation"][f"{stream}_sha256"]
                        and record_now["bytes"]
                        == raw_record["post_exit_observation"][f"{stream}_bytes"],
                        f"log record hash mismatch: {key}/{name}",
                    )
                raw_files[name] = {
                    "path": f"{c.ARCHIVE_DIR}/runs/{key}/{name}",
                    **record_now,
                }

            config_path = repo / "configs" / f"{key}.toml"
            config_bytes = config_path.read_bytes()
            config_record = file_record(config_path)
            expected_config = c.FORMAL_CONFIG_SHA256[key]
            _require(config_record["sha256"] == expected_config, f"config hash mismatch: {key}")
            site_snapshot = site_formal / "config" / f"{key}.toml"
            site_official = Path(raw_record["config"]["official_path"])
            _require(
                site_snapshot.read_bytes() == config_bytes
                and site_official.read_bytes() == config_bytes,
                f"config snapshot is not byte-identical: {key}",
            )
            _require(
                raw_record["config"]["official_sha256"] == expected_config
                and raw_record["config"]["snapshot_sha256"] == expected_config,
                f"raw record config hashes mismatch: {key}",
            )

            record = _normalize_record(raw_record, key, method, seed, repo)
            record["source"] = {
                "record": f"{c.SITE_FORMAL_DIR}/runs/{key}/record.json",
                "record_sha256": sha256_bytes(raw_record_path.read_bytes()),
                "verify": f"{c.SITE_FORMAL_DIR}/runs/{key}/verify.json",
                "verify_sha256": sha256_bytes(raw_verify_path.read_bytes()),
                "preflight": f"{c.SITE_FORMAL_DIR}/preflight.json",
                "preflight_sha256": preflight_sha,
                "path_normalization": (
                    "Workspace-absolute paths rewritten relative to the repository root; "
                    "numeric, timing, ordering, exit-code and hash fields unchanged."
                ),
            }
            record_path = run_dir / "record.json"
            write_json(record_path, record)

            report = load_json(run_dir / "report.json")
            labels_dir = site_paper / "data" / c.DATASET_NAME
            recomputed: dict[str, Any] = {}
            for split, size in c.SPLIT_SIZES.items():
                truth = _load_labels(labels_dir / f"Y_{split}.npy")
                with _NpzReader(run_dir / "predictions.npz") as predictions:
                    probabilities = predictions[split]
                fresh = recompute_split(truth, probabilities)
                reported = report["metrics"][split]["score"]
                _require(
                    truth.shape == (size,) and abs(fresh["recomputed"] - reported) < 1e-12,
                    f"recomputed accuracy mismatch: {key}/{split}",
                )
                site_value = raw_verify["recomputed_accuracy"][split]
                _require(
                    abs(fresh["recomputed"] - site_value["recomputed"]) < 1e-15
                    and fresh["exact_half_ties"]["count"] == site_value["exact_half_ties"]["count"]
                    and fresh["exact_half_ties"]["indices"]
                    == site_value["exact_half_ties"]["indices"]
                    and fresh["exact_half_ties"]["labels"]
                    == site_value["exact_half_ties"]["labels"],
                    f"recomputation disagrees with site verification: {key}/{split}",
                )
                recomputed[split] = {
                    "rule": c.PROBABILITY_RULE,
                    "recomputed": fresh["recomputed"],
                    "reported_score": reported,
                    "abs_diff": abs(fresh["recomputed"] - reported),
                    "correct_count": fresh["correct_count"],
                    "class_zero_count": fresh["class_zero_count"],
                    "class_one_count": fresh["class_one_count"],
                    "exact_half_ties": fresh["exact_half_ties"],
                }

            all_output_files = sorted(path for path in site_out.rglob("*") if path.is_file())
            event_files = [path for path in all_output_files if "events.out.tfevents." in path.name]
            excluded = {
                "checkpoint.pt": file_record(site_out / "checkpoint.pt"),
                "DONE": file_record(site_out / "DONE"),
            }
            known = {site_out / name for name in c.RAW_ARTIFACT_NAMES}
            known |= {site_out / "checkpoint.pt", site_out / "DONE"}
            unknown = [
                path.relative_to(site_out).as_posix()
                for path in all_output_files
                if path not in event_files and path not in known
            ]
            _require(not unknown, f"unclassified output files for {key}: {unknown}")
            for name, record_now in excluded.items():
                site_hash = raw_verify["output_file_hashes"][name]
                _require(
                    record_now["sha256"] == site_hash["sha256"]
                    and record_now["bytes"] == site_hash["bytes"],
                    f"excluded artifact hash mismatch: {key}/{name}",
                )

            manifest["runs"].append(
                {
                    "key": key,
                    "method": method,
                    "seed": seed,
                    "order_index": index,
                    "exit_code": raw_record["exit_code"],
                    "config": {
                        "path": f"configs/{key}.toml",
                        "sha256": expected_config,
                        "bytes": config_record["bytes"],
                        "upstream_path": c.FORMAL_CONFIG_UPSTREAM_PATH[key],
                    },
                    "raw_files": raw_files,
                    "records": {
                        "record": {
                            "path": f"{c.ARCHIVE_DIR}/runs/{key}/record.json",
                            **file_record(record_path),
                        }
                    },
                    "timing": {
                        "timer": raw_record["timer"],
                        "wall_clock_seconds": raw_record["wall_clock_seconds"],
                        "wall_clock_perf_start": raw_record["wall_clock_perf_start"],
                        "wall_clock_perf_end": raw_record["wall_clock_perf_end"],
                        "wall_start": raw_record["wall_start"],
                        "wall_end": raw_record["wall_end"],
                        "official_timer": report["time"],
                        "official_timer_seconds": parse_timer(report["time"]),
                    },
                    "summary": {
                        "function": report["function"],
                        "scores": {
                            split: report["metrics"][split]["score"] for split in c.SPLIT_SIZES
                        },
                        "n_parameters": report["n_parameters"],
                        "gpus": report["gpus"],
                        "time": report["time"],
                    },
                    "training": {
                        "epoch_size": report["epoch_size"],
                        "best_step": report["best_step"],
                        "best_epoch": raw_verify["best_epoch"],
                        "epochs_run": raw_verify["epochs_run"],
                        "final_step": raw_verify["final_step"],
                        "early_stopping_patience": raw_verify["early_stopping_patience"],
                        "early_stopping_bad_updates": raw_verify["early_stopping_bad_updates"],
                    },
                    "recomputed_accuracy": recomputed,
                    "site": {
                        "status": raw_verify["status"],
                        "checks_total": len(raw_verify["checks"]),
                        "checks_failed": raw_verify["failed_checks"],
                        "record_path": f"{c.SITE_FORMAL_DIR}/runs/{key}/record.json",
                        "record_sha256": sha256_bytes(raw_record_path.read_bytes()),
                        "verify_path": f"{c.SITE_FORMAL_DIR}/runs/{key}/verify.json",
                        "verify_sha256": sha256_bytes(raw_verify_path.read_bytes()),
                        "output_path": normalize_repo_path(raw_record["output_path"], repo),
                        "excluded_artifacts": excluded,
                        "tensorboard_event_files": len(event_files),
                    },
                }
            )

        # Auxiliary TabM head selection stays only in the original working site.
        for seed in c.SEEDS:
            for tag in ("best-head", "greedy-heads"):
                head_dir = site_exp / "tabm" / f"seed-{seed}-{tag}-evaluation" / "0"
                head_report_path = head_dir / "report.json"
                head_report = load_json(head_report_path)
                heads = head_report.get("heads")
                _require(
                    isinstance(heads, list)
                    and all(isinstance(head, int) and 0 <= head < 32 for head in heads)
                    and "head_selection_time" in head_report,
                    f"unexpected official head-selection report: seed={seed} {tag}",
                )
                manifest["auxiliary"]["items"].append(
                    {
                        "run_key": f"tabm-seed-{seed}",
                        "kind": tag,
                        "site_path": normalize_repo_path(head_dir, repo),
                        "archived": False,
                        "report_path": normalize_repo_path(head_report_path, repo),
                        "report_bytes": head_report_path.stat().st_size,
                        "report_sha256": sha256_bytes(head_report_path.read_bytes()),
                        "heads": heads,
                        "head_selection_time": head_report["head_selection_time"],
                    }
                )
        for seed in c.SEEDS:
            for tag in ("best-head", "greedy-heads"):
                sibling = site_exp / "mlp" / f"seed-{seed}-{tag}-evaluation"
                _require(
                    not sibling.exists(),
                    f"plain MLP unexpectedly has a head-selection sibling: {sibling.name}",
                )

        write_json(staging / "manifest.json", manifest)
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest


def _load_labels(path: Path) -> Any:
    import numpy as np

    return np.load(path, allow_pickle=False)


class _NpzReader:
    """Tiny context manager that closes an ``np.load`` archive."""

    def __init__(self, path: Path) -> None:
        import numpy as np

        self._file = np.load(path, allow_pickle=False)

    def __enter__(self) -> Any:
        return self._file

    def __exit__(self, *_: object) -> None:
        self._file.close()
