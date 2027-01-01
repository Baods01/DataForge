"""Thin runner around the unmodified official ``paper/bin/model.py`` entry point."""

from __future__ import annotations

import datetime as dt
import os
import subprocess
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import constants as c
from .integrity import file_record, load_json, sha256_file, write_json
from .provenance import check_provenance

DEFAULT_PYTHON = ".venv/Scripts/python.exe"
DEFAULT_FORMAL_OUTPUT_ROOT = f"{c.PAPER_DIR}/exp/dataforge-repro-v1"
DEFAULT_FORMAL_RECORDS_ROOT = ".work/dataforge/runs/repro-v1"
DEFAULT_SMOKE_OUTPUT_ROOT = ".work/dataforge/smoke-v1/output"
DEFAULT_SMOKE_RECORDS_ROOT = ".work/dataforge/smoke-v1/records"


@dataclass(frozen=True)
class RunPlan:
    """Validated, side-effect-free description of one official-entry launch."""

    profile: str
    nonformal: bool
    key: str
    method: str
    seed: int
    repo_root: Path
    paper_dir: Path
    python: Path
    config_path: Path
    config_sha256: str
    config_kind: str
    output_root: Path
    output_dir: Path
    output_arg: str
    records_root: Path
    record_dir: Path
    stdout_path: Path
    stderr_path: Path
    order_required: tuple[str, ...]
    head_dirs: tuple[Path, ...]


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _display(path: Path, repo: Path) -> str:
    try:
        return path.resolve().relative_to(repo.resolve()).as_posix()
    except ValueError:
        return path.name


def _read_config(path: Path) -> dict[str, Any]:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise ValueError(f"cannot read config {path.name}: {error}") from error


def plan_run(
    root: Path | str = c.REPO_ROOT,
    method: str = "mlp",
    seed: int = 0,
    *,
    smoke: bool = False,
    config: str | Path | None = None,
    output_root: str | Path | None = None,
    records_root: str | Path | None = None,
    python: str | Path | None = None,
) -> RunPlan:
    """Validate paths and frozen inputs, returning a plan without touching the disk."""

    if method not in c.METHODS:
        raise ValueError(f"method must be one of {c.METHODS}, got {method!r}")
    if seed not in c.SEEDS:
        raise ValueError(f"seed must be one of {c.SEEDS}, got {seed!r}")
    repo = Path(root).resolve()
    paper_dir = repo / c.PAPER_DIR
    if not (paper_dir / "pixi.toml").is_file() or not (paper_dir / "bin" / "model.py").is_file():
        raise ValueError(
            "the fixed upstream subset is missing under third_party/tabm/paper; "
            "restore it before running"
        )
    key = c.run_key(method, seed)
    index = c.FORMAL_ORDER.index((method, seed))
    work_dir = (repo / ".work").resolve()

    python_path = _resolve(repo, DEFAULT_PYTHON if python is None else python)
    if config is None:
        if smoke:
            raise ValueError("--smoke requires --config (use configs/smoke/mlp-seed-0-1epoch.toml)")
        config_path = repo / "configs" / f"{key}.toml"
    else:
        config_path = _resolve(repo, config)
    if not config_path.is_file():
        raise ValueError(f"config not found: {config_path.name}")
    if not config_path.is_relative_to(repo):
        raise ValueError("config must live inside the repository")
    config_sha = sha256_file(config_path)
    cfg = _read_config(config_path)
    arch = cfg.get("model", {}).get("arch_type")
    n_epochs = cfg.get("n_epochs")
    if cfg.get("seed") != seed:
        raise ValueError(f"config seed {cfg.get('seed')!r} does not match --seed {seed}")
    if arch != ("plain" if method == "mlp" else "tabm"):
        raise ValueError(f"config arch_type {arch!r} does not match --method {method}")

    if smoke:
        if config_sha in set(c.FORMAL_CONFIG_SHA256.values()):
            raise ValueError("--smoke refuses an official formal config")
        if not isinstance(n_epochs, int) or isinstance(n_epochs, bool) or n_epochs < 1:
            raise ValueError("a smoke config must set a positive finite n_epochs (e.g. 1)")
        config_kind = "nonformal-smoke"
        out_root = _resolve(repo, DEFAULT_SMOKE_OUTPUT_ROOT if output_root is None else output_root)
        rec_root = _resolve(
            repo, DEFAULT_SMOKE_RECORDS_ROOT if records_root is None else records_root
        )
        if not out_root.is_relative_to(work_dir) or not rec_root.is_relative_to(work_dir):
            raise ValueError("--smoke outputs and records must stay under .work/")
        output_dir = out_root / method / f"seed-{seed}-evaluation" / "0"
        # Outside the official paper/ tree, so the official head-selection
        # branch is skipped by its own documented condition; MLP has no heads.
        output_arg = str(output_dir)
        head_dirs: tuple[Path, ...] = ()
        order_required: tuple[str, ...] = ()
        profile = "smoke"
    else:
        if config_sha != c.FORMAL_CONFIG_SHA256[key]:
            raise ValueError(
                "formal mode requires the frozen official config digest for this method/seed; "
                "use --smoke for a non-formal config"
            )
        if n_epochs != -1:
            raise ValueError("the official formal config must keep n_epochs = -1")
        config_kind = "official-formal"
        out_root = _resolve(
            repo, DEFAULT_FORMAL_OUTPUT_ROOT if output_root is None else output_root
        )
        rec_root = _resolve(
            repo, DEFAULT_FORMAL_RECORDS_ROOT if records_root is None else records_root
        )
        allowed_output = (paper_dir / "exp").resolve()
        if not out_root.is_relative_to(allowed_output):
            raise ValueError(
                "formal outputs must stay under third_party/tabm/paper/exp so the official "
                "entry keeps its project-directory behaviour (including head selection)"
            )
        if not rec_root.is_relative_to(work_dir):
            raise ValueError("formal run records must stay under .work/")
        output_dir = out_root / method / f"seed-{seed}-evaluation" / "0"
        output_arg = output_dir.relative_to(paper_dir).as_posix()
        head_dirs = (
            (
                out_root / "tabm" / f"seed-{seed}-best-head-evaluation" / "0",
                out_root / "tabm" / f"seed-{seed}-greedy-heads-evaluation" / "0",
            )
            if method == "tabm"
            else ()
        )
        order_required = tuple(c.RUN_KEYS[:index])
        profile = "formal"

    record_dir = rec_root / key
    return RunPlan(
        profile=profile,
        nonformal=smoke,
        key=key,
        method=method,
        seed=seed,
        repo_root=repo,
        paper_dir=paper_dir,
        python=python_path,
        config_path=config_path,
        config_sha256=config_sha,
        config_kind=config_kind,
        output_root=out_root,
        output_dir=output_dir,
        output_arg=output_arg,
        records_root=rec_root,
        record_dir=record_dir,
        stdout_path=record_dir / "stdout.log",
        stderr_path=record_dir / "stderr.log",
        order_required=order_required,
        head_dirs=head_dirs,
    )


def _make_parents(path: Path) -> list[Path]:
    missing: list[Path] = []
    current = path
    while not current.exists():
        missing.append(current)
        current = current.parent
    created: list[Path] = []
    for directory in reversed(missing):
        directory.mkdir()
        created.append(directory)
    return created


def launch(plan: RunPlan) -> int:
    """Launch the official entry once, save raw logs and a relative record.

    The returned value is the child's exit code. Preconditions raise instead of
    overwriting existing outputs or continuing after a failed earlier run.
    """

    provenance = check_provenance(plan.repo_root)
    if not provenance["all_valid"]:
        raise RuntimeError(
            "frozen inputs do not match their provenance: " + ", ".join(provenance["checks_failed"])
        )
    if not plan.python.is_file():
        raise RuntimeError(
            "training interpreter not found (.venv is intentionally not committed); "
            "prepare the locked environment first"
        )
    for previous in plan.order_required:
        previous_record = plan.records_root / previous / "record.json"
        if not previous_record.is_file():
            raise RuntimeError(
                f"previous formal run has no record in this records root: {previous}"
            )
        if load_json(previous_record).get("exit_code") != 0:
            raise RuntimeError(
                f"previous formal run {previous} did not exit 0; refusing to continue"
            )
    protected = [plan.record_dir, plan.output_dir, *plan.head_dirs]
    existing = [path for path in protected if path.exists()]
    if existing:
        raise FileExistsError(
            "refusing to overwrite an existing output or record: "
            + ", ".join(_display(path, plan.repo_root) for path in existing)
        )

    plan.record_dir.mkdir(parents=True)
    created = _make_parents(plan.output_dir.parent)
    if plan.output_dir.exists():
        raise FileExistsError("output directory appeared before launch")

    argv = [
        str(plan.python),
        "bin/model.py",
        str(plan.config_path),
        "--output",
        plan.output_arg,
    ]
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    recorded_command = [
        _display(plan.python, plan.repo_root),
        "bin/model.py",
        _display(plan.config_path, plan.repo_root),
        "--output",
        _display(plan.output_dir, plan.repo_root),
    ]
    record: dict[str, Any] = {
        "record_version": 1,
        "profile": plan.profile,
        "nonformal": plan.nonformal,
        "run_key": plan.key,
        "run_index": (
            c.FORMAL_ORDER.index((plan.method, plan.seed)) if not plan.nonformal else None
        ),
        "method": plan.method,
        "seed": plan.seed,
        "order": list(c.RUN_KEYS),
        "order_required_completed": list(plan.order_required),
        "cwd": _display(plan.paper_dir, plan.repo_root),
        "python_executable": _display(plan.python, plan.repo_root),
        "command": recorded_command,
        "command_line": subprocess.list2cmdline(recorded_command),
        "env_overrides": {"PYTHONUTF8": "1"},
        "config": {
            "path": _display(plan.config_path, plan.repo_root),
            "sha256": plan.config_sha256,
            "kind": plan.config_kind,
            "official_sha256": c.FORMAL_CONFIG_SHA256.get(plan.key),
        },
        "upstream_commit": c.UPSTREAM_COMMIT,
        "model_py_sha256": sha256_file(plan.paper_dir / "bin" / "model.py"),
        "timer": c.WALL_TIMER_DESCRIPTION,
        "output_dir": _display(plan.output_dir, plan.repo_root),
        "parent_dirs_created": [_display(path, plan.repo_root) for path in created],
        "stdout_path": _display(plan.stdout_path, plan.repo_root),
        "stderr_path": _display(plan.stderr_path, plan.repo_root),
        "command_note": (
            "Paths in command are recorded relative to the repository root; the process "
            "is launched with those paths resolved, with cwd set to the fixed official "
            "paper/ directory and the --output argument expressed relative to paper/ "
            "(formal) or absolute under .work (smoke)."
        ),
    }

    with open(plan.stdout_path, "wb") as stdout_file, open(plan.stderr_path, "wb") as stderr_file:
        t0 = time.perf_counter()
        wall_start = dt.datetime.now().astimezone()
        process = subprocess.Popen(
            argv,
            cwd=str(plan.paper_dir),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=stdout_file,
            stderr=stderr_file,
        )
        exit_code = process.wait()
        wall_end = dt.datetime.now().astimezone()
        t1 = time.perf_counter()

    record.update(
        {
            "exit_code": exit_code,
            "wall_clock_seconds": round(t1 - t0, 6),
            "wall_clock_perf_start": t0,
            "wall_clock_perf_end": t1,
            "wall_start": wall_start.isoformat(),
            "wall_end": wall_end.isoformat(),
            "recorded_at": dt.datetime.now().astimezone().isoformat(),
            "post_exit_observation": {
                "DONE_exists": (plan.output_dir / "DONE").exists(),
                "report_json_exists": (plan.output_dir / "report.json").exists(),
                **{f"stdout_{key}": value for key, value in file_record(plan.stdout_path).items()},
                **{f"stderr_{key}": value for key, value in file_record(plan.stderr_path).items()},
            },
        }
    )
    write_json(plan.record_dir / "record.json", record)
    record_display = _display(plan.record_dir / "record.json", plan.repo_root)
    print(
        f"{plan.key}: exit_code={exit_code} wall_clock_seconds={record['wall_clock_seconds']} "
        f"output={record['output_dir']} record={record_display}"
    )
    return exit_code
