"""Frozen identities and protocol constants for the DataForge evidence set.

The values in this module are copied from the approved experiment baseline and
from the original formal-run preflight. They are intentionally explicit so that
the archived evidence can be checked without trusting a local working site.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final

PACKAGE_DIR: Final = Path(__file__).resolve().parent
REPO_ROOT: Final = PACKAGE_DIR.parents[1]

UPSTREAM_REPOSITORY: Final = "https://github.com/yandex-research/tabm"
UPSTREAM_COMMIT: Final = "b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c"
UPSTREAM_LICENSE: Final = "Apache-2.0"
UPSTREAM_TREE_NAME: Final = f"tabm-{UPSTREAM_COMMIT}"
UPSTREAM_ARCHIVE_URL: Final = (
    f"https://codeload.github.com/yandex-research/tabm/tar.gz/{UPSTREAM_COMMIT}"
)
UPSTREAM_ARCHIVE_BYTES: Final = 9_941_269
UPSTREAM_ARCHIVE_SHA256: Final = "d829ff1c0754bb54ca94bd0e3561d5702a15137b0483fb10026a02af0a9a45b2"

THIRD_PARTY_DIR: Final = "third_party/tabm"
PAPER_DIR: Final = "third_party/tabm/paper"
UPSTREAM_FILE_SHA256: Final[dict[str, str]] = {
    "LICENSE": "24330ebf083bc17c1db833b0109ef6ffc9019449330e9e4ec9797c061185c7a6",
    "paper/pixi.toml": "67068254af7946cf4916569ccf10f1a82abf1c02e5328d9920413d486afd0727",
    "paper/bin/model.py": "81144b9f520d3e57d9c5b3a8b0dfb1f800191d57dee229148fe88211df15dd19",
    "paper/lib/__init__.py": "72ca7dccf1acfad78771f9f0b7e9c90406873ee537c48bfb1d4c13952cc9c37c",
    "paper/lib/data.py": "1eb8e21beb82919883723fc7af5e89b105409b54fc63eb9f0fb06899ce5e05de",
    "paper/lib/deep.py": "3ce61b09a60a7762c4f338d467bc2f0ace679d6c5bcaa5f78a2bcf60ae4f91d8",
    "paper/lib/env.py": "72ac14111e18a29762dda6c630e77d46e6eda520f93fc117837a1e072ba0841d",
    "paper/lib/metrics.py": "4e6a656dc4c2af8119120ef32e8072b44d9985be16d250e0f151c2681ae896da",
    "paper/lib/util.py": "ac7b4e0f7d02b13f4b4bc285bf224a2e5930bc21bb74ac285e628abe1bffda75",
}
EXPECTED_MODEL_SHA256: Final = UPSTREAM_FILE_SHA256["paper/bin/model.py"]

METHODS: Final = ("mlp", "tabm")
SEEDS: Final = (0, 1, 2)
FORMAL_ORDER: Final[tuple[tuple[str, int], ...]] = (
    ("mlp", 0),
    ("mlp", 1),
    ("mlp", 2),
    ("tabm", 0),
    ("tabm", 1),
    ("tabm", 2),
)


def run_key(method: str, seed: int) -> str:
    """Return the canonical archive key for one method and seed."""

    return f"{method}-seed-{seed}"


RUN_KEYS: Final = tuple(run_key(method, seed) for method, seed in FORMAL_ORDER)
EXPERIMENT_NAME: Final = "dataforge-formal-v1"
FORMAL_CONFIG_SHA256: Final[dict[str, str]] = {
    "mlp-seed-0": "e1dd83d9121a546159a1762fb9defc5513fc2be8ea926539ccd86c08b0bc46a0",
    "mlp-seed-1": "255aaaad3fef2626c98a8b76c94ad08d3b72ad92e88648d1b13825839f6af4df",
    "mlp-seed-2": "de27bc29a60a1a69511c1f73eef4ca1a0939ec943ed8c579e77e2146ce9ef508",
    "tabm-seed-0": "e58c0ee1279c39e415d3fc53dba8f65d67159e6af7b82f15fdc03ef547618fa5",
    "tabm-seed-1": "7dfc3120ef43583bae1974f756dcd2f382be0083840348c2c13e9e7b0a60aa9c",
    "tabm-seed-2": "97b3097c2de1f815c6b09fa040e2f36e4dce4a076df14f3f6726fbde5edb2fea",
}
FORMAL_CONFIG_UPSTREAM_PATH: Final[dict[str, str]] = {
    key: (f"paper/exp/{method}/why/classif-num-medium-0-wine/0-evaluation/{seed}.toml")
    for (method, seed), key in zip(FORMAL_ORDER, RUN_KEYS, strict=True)
}

NONFORMAL_SMOKE_CONFIG: Final = "configs/smoke/mlp-seed-0-1epoch.toml"
NONFORMAL_SMOKE_CONFIG_KEY: Final = "mlp-seed-0-1epoch"
NONFORMAL_SMOKE_SHA256: Final = "98040dbfa0ac0e24e0530a41f737c72d05ae6b4e3761ea0e3db54ff61cb2c2b8"

DATASET_NAME: Final = "classif-num-medium-0-wine"
DATA_ARCHIVE_URL: Final = "https://huggingface.co/datasets/rototoHF/tabm-data"
DATA_ARCHIVE_SHA256: Final = "d8038250c20a83f241bab822c32b71c622c032b8c25559e9ab26caeafca5385d"
DATA_ARCHIVE_BYTES: Final = 1_034_147_840
DATASET_FILES: Final[dict[str, dict[str, Any]]] = {
    "info.json": {
        "bytes": 205,
        "sha256": "6bd37594be9612f1d73c2749b63a382fe0529288b930d6c26fd3650ab9658cc0",
    },
    "READY": {
        "bytes": 0,
        "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    },
    "X_num_test.npy": {
        "bytes": 23756,
        "sha256": "eeb6803a8ce7e2e6d3a03e7a3eb73f494ab5c08701366d7dc7943cbb36c7db4c",
    },
    "X_num_train.npy": {
        "bytes": 78756,
        "sha256": "6592832ba5b21a14daa21bc6d2d2a900d33477da8848aca0af492c6d19b921ff",
    },
    "X_num_val.npy": {
        "bytes": 10248,
        "sha256": "40624cf98568cd7162550b23471764c2381421acd01e35be40f7eceb2b47b681",
    },
    "Y_test.npy": {
        "bytes": 4424,
        "sha256": "ecea83e25ad3cba15e22f231b83465830a4b48346de48ded3de95bde500a6b04",
    },
    "Y_train.npy": {
        "bytes": 14424,
        "sha256": "89b42dfdcfc8b8b34fd5a42d09c6b279827d960c92aa27c3602023ba615e8817",
    },
    "Y_val.npy": {
        "bytes": 1968,
        "sha256": "0fa2bb1a6346356a68b6ad4def8902bca309d86f7699c4d223b7933780ab4548",
    },
}
SPLIT_SIZES: Final[dict[str, int]] = {"train": 1787, "val": 230, "test": 537}
SPLIT_CLASS_COUNTS: Final[dict[str, tuple[int, int]]] = {
    "train": (896, 891),
    "val": (109, 121),
    "test": (272, 265),
}
CACHE_NAME: Final = (
    "build_dataset__classif-num-medium-0-wine__ab1828c895a3404e62f53860d501bb2a.pickle"
)
CACHE_BYTES: Final = 153_993
CACHE_SHA256: Final = "0efda28400c67c6d5d63c031998538bf96c92d5f0b8c4df0e10e3524e6725565"

LOCK_FILE: Final = "requirements.lock.txt"
LOCK_LINES: Final = 48
LOCK_SHA256_RAW: Final = "69024649fb8d42a06567f5b472e932e77a25282da9559850718dd859ba2fc29c"
LOCK_SHA256_LF: Final = "da1ea76d8098ae931d1c3224253d06c91a9f6312122bd86c7377322c5560f78a"

EXPECTED_EPOCH_SIZE: Final = 56
EXPECTED_N_PARAMETERS: Final[dict[str, int]] = {"mlp": 193106, "tabm": 896576}
RECORDED_GPU: Final = "NVIDIA GeForce RTX 4060 Laptop GPU"
OFFICIAL_FUNCTION: Final = "bin\\model.main"
PROBABILITY_RULE: Final = (
    "official lib/metrics.py: labels = np.round(probs) on the saved float32 "
    "probabilities; exact 0.5 rounds to class 0 (banker's rounding)"
)
WALL_TIMER_DESCRIPTION: Final = (
    "time.perf_counter() monotonic; start immediately before Popen, end immediately after wait()"
)
WALL_TIMER_SCOPE: Final = (
    "official entry process only: interpreter start, imports, data loading, training, "
    "validation/early stopping, final evaluation, head selection if any and output "
    "writing; excludes installation, download, manual action and post-processing"
)

ARCHIVE_DIR: Final = "results/formal"
ARCHIVE_MANIFEST: Final = "results/formal/manifest.json"
ARCHIVE_VERIFICATION: Final = "results/formal/verification.json"
RAW_ARTIFACT_NAMES: Final = (
    "report.json",
    "summary.json",
    "predictions.npz",
    "stdout.log",
    "stderr.log",
)
SITE_FORMAL_DIR: Final = ".work/formal"
SITE_UPSTREAM_PAPER: Final = f".work/upstream/tabm/{UPSTREAM_TREE_NAME}/paper"


def site_output_path(method: str, seed: int) -> str:
    """Return the original formal output directory relative to the repository root."""

    return f"{SITE_UPSTREAM_PAPER}/exp/{EXPERIMENT_NAME}/{method}/seed-{seed}-evaluation/0"


def upstream_config_path(method: str, seed: int) -> str:
    """Return the official config path relative to the extracted upstream tree root."""

    return f"paper/exp/{method}/why/classif-num-medium-0-wine/0-evaluation/{seed}.toml"
