"""Tests for side-effect-free validation of official-entry run plans."""

from __future__ import annotations

from pathlib import Path

import pytest

from dataforge import constants as c
from dataforge.runner import plan_run

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_formal_default_plan_uses_only_frozen_inputs_and_ignored_outputs() -> None:
    plan = plan_run(REPO_ROOT, "mlp", 0)

    assert plan.profile == "formal"
    assert plan.nonformal is False
    assert plan.config_path == (REPO_ROOT / "configs" / "mlp-seed-0.toml").resolve()
    assert plan.config_sha256 == c.FORMAL_CONFIG_SHA256["mlp-seed-0"]
    assert plan.config_kind == "official-formal"
    assert (
        plan.output_dir
        == (
            REPO_ROOT
            / c.PAPER_DIR
            / "exp"
            / "dataforge-repro-v1"
            / "mlp"
            / "seed-0-evaluation"
            / "0"
        ).resolve()
    )
    assert plan.output_arg == "exp/dataforge-repro-v1/mlp/seed-0-evaluation/0"
    assert plan.output_dir.is_relative_to((REPO_ROOT / c.PAPER_DIR).resolve())
    assert plan.records_root.is_relative_to((REPO_ROOT / ".work").resolve())
    assert plan.order_required == ()
    assert plan.head_dirs == ()


def test_formal_tabm_plan_requires_previous_runs_and_guards_head_siblings() -> None:
    plan = plan_run(REPO_ROOT, "tabm", 1)

    assert plan.order_required == c.RUN_KEYS[:4]
    assert len(plan.head_dirs) == 2
    assert {path.parent.name for path in plan.head_dirs} == {
        "seed-1-best-head-evaluation",
        "seed-1-greedy-heads-evaluation",
    }


def test_formal_plan_rejects_outputs_outside_the_official_paper_tree() -> None:
    with pytest.raises(ValueError, match="paper/exp"):
        plan_run(REPO_ROOT, "mlp", 0, output_root=".work/looks-fine-but-is-not-formal")


def test_formal_plan_rejects_a_non_formal_config() -> None:
    with pytest.raises(ValueError, match="formal mode requires"):
        plan_run(REPO_ROOT, "mlp", 0, config=c.NONFORMAL_SMOKE_CONFIG)


def test_formal_plan_rejects_a_config_for_another_method() -> None:
    with pytest.raises(ValueError, match="does not match --method"):
        plan_run(REPO_ROOT, "tabm", 0, config="configs/mlp-seed-0.toml")


def test_smoke_plan_stays_in_work_and_does_not_expect_heads() -> None:
    plan = plan_run(REPO_ROOT, "mlp", 0, smoke=True, config="configs/smoke/mlp-seed-0-1epoch.toml")

    assert plan.profile == "smoke"
    assert plan.nonformal is True
    assert plan.config_kind == "nonformal-smoke"
    assert (
        plan.output_dir
        == (
            REPO_ROOT
            / ".work"
            / "dataforge"
            / "smoke-v1"
            / "output"
            / "mlp"
            / "seed-0-evaluation"
            / "0"
        ).resolve()
    )
    assert (
        plan.records_root == (REPO_ROOT / ".work" / "dataforge" / "smoke-v1" / "records").resolve()
    )
    assert plan.order_required == ()
    assert plan.head_dirs == ()


def test_smoke_plan_requires_an_explicit_config() -> None:
    with pytest.raises(ValueError, match="requires --config"):
        plan_run(REPO_ROOT, "mlp", 0, smoke=True)


def test_smoke_plan_refuses_an_official_formal_config() -> None:
    with pytest.raises(ValueError, match="refuses an official"):
        plan_run(REPO_ROOT, "mlp", 0, smoke=True, config="configs/mlp-seed-0.toml")


def test_smoke_plan_rejects_outputs_or_records_outside_work() -> None:
    with pytest.raises(ValueError, match="under .work"):
        plan_run(
            REPO_ROOT,
            "mlp",
            0,
            smoke=True,
            config=c.NONFORMAL_SMOKE_CONFIG,
            output_root="results/not-allowed",
        )
    with pytest.raises(ValueError, match="under .work"):
        plan_run(
            REPO_ROOT,
            "mlp",
            0,
            smoke=True,
            config=c.NONFORMAL_SMOKE_CONFIG,
            records_root="records/not-allowed",
        )


def test_smoke_config_seed_must_match_requested_seed() -> None:
    with pytest.raises(ValueError, match="does not match --seed"):
        plan_run(REPO_ROOT, "mlp", 1, smoke=True, config=c.NONFORMAL_SMOKE_CONFIG)


def test_formal_plan_rejects_a_config_with_wrong_seed_field() -> None:
    with pytest.raises(ValueError, match="does not match --seed"):
        # Hashing alone would reject this too; the seed field is checked first.
        plan_run(REPO_ROOT, "mlp", 1, config="configs/mlp-seed-0.toml")
