"""Unit tests for centralized .env settings and CLI configuration resolution."""

from __future__ import annotations

import json
from pathlib import Path

from inkling_turbo.env import Settings, reload_settings


def _clear_inkling_env(monkeypatch) -> None:
    keys = [
        "INKLING_ENV_FILE",
        "INKLING_MODELS_DIR",
        "INKLING_DATA_DIR",
        "INKLING_RESULTS_DIR",
        "INKLING_MODEL_REPO",
        "INKLING_LOCAL_MODEL_DIR",
        "INKLING_DFLASH2_REPO",
        "INKLING_LOCAL_DFLASH2_DIR",
        "INKLING_DFLASH2_PATH",
        "INKLING_CHAT_TEMPLATE_PATH",
        "INKLING_DISTILL_CACHE_DIR",
        "INKLING_DISTILL_OUT_DIR",
        "HF_HUB_DISABLE_XET",
        "INKLING_CHUNK_SIZE",
        "INKLING_USE_FUSED_KERNELS",
        "INKLING_DENSE_BITS",
        "INKLING_HEAD_BITS",
        "INKLING_DRAFT_MODE",
        "INKLING_DRAFT_BITS",
        "INKLING_DRAFT_HEAD_BITS",
        "INKLING_BLOCK_SIZE",
        "INKLING_ADAPTIVE_DRAFT",
        "INKLING_MIN_TAU_THRESHOLD",
        "INKLING_MOE_TOP_K",
        "INKLING_MOE_CORE_K",
        "INKLING_MOE_PASS3_K",
        "INKLING_MOE_TOP_P",
        "INKLING_MOE_MIN_K",
        "INKLING_VARLOOP_MODE",
        "INKLING_VARLOOP_THRESH",
        "INKLING_VARLOOP_PASS3_K",
        "INKLING_VARLOOP_MAX_PASSES",
    ]
    for k in keys:
        monkeypatch.delenv(k, raising=False)


def test_default_settings(tmp_path: Path, monkeypatch) -> None:
    _clear_inkling_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    s = Settings.load(env_file=tmp_path / "nonexistent.env")

    assert s.env_file is None
    assert s.models_dir == Path("models")
    assert s.data_dir == Path("data")
    assert s.results_dir == Path("benchmarks/results")
    assert s.model_repo == "VisualInference/Inkling-2-Mini-MLX-3bit"
    assert s.local_model_dir == Path("models/VisualInference--Inkling-2-Mini-MLX-3bit")
    assert s.dflash2_repo == "incoai/Inkling-2-Mini-DFlash2"
    assert s.local_dflash2_dir == Path("models/incoai--Inkling-2-Mini-DFlash2")
    assert s.dflash2_path == Path("models/incoai--Inkling-2-Mini-DFlash2/model.safetensors")
    assert s.chat_template_path is None
    assert s.distill_cache_dir == Path("data/dflash2_distill_cache")
    assert s.distill_out_dir == Path("models/inkling2-dflash2-zhtw")
    assert s.chunk_size == 2048
    assert s.use_fused_kernels is True
    assert s.dense_bits is None
    assert s.head_bits is None
    assert s.draft_mode == "off"
    assert s.adaptive_draft is False
    assert s.moe_top_k == 8
    assert s.moe_core_top_k is None

    rt = s.to_runtime_config()
    assert rt.chunk_size == 2048
    assert rt.use_fused_kernels is True
    assert rt.moe_top_k == 8
    # summary_dict must be cleanly JSON-serializable
    json.dumps(s.summary_dict())


def test_dotenv_loading_and_derived_paths(tmp_path: Path, monkeypatch) -> None:
    _clear_inkling_env(monkeypatch)
    env_path = tmp_path / "custom.env"
    env_path.write_text(
        "\n".join(
            [
                "# Comment line",
                f'INKLING_MODELS_DIR="{tmp_path}/wts"',
                f"export INKLING_DATA_DIR='{tmp_path}/datasets'",
                f"INKLING_RESULTS_DIR={tmp_path}/out # inline comment",
                "INKLING_MODEL_REPO=custom/Inkling-Repo",
                "INKLING_CHUNK_SIZE=1024",
                "INKLING_USE_FUSED_KERNELS=false",
                "INKLING_DENSE_BITS=4",
                "INKLING_HEAD_BITS=4",
                "INKLING_DRAFT_MODE=dflash2",
                "INKLING_BLOCK_SIZE=8",
                "INKLING_ADAPTIVE_DRAFT=true",
                "INKLING_MIN_TAU_THRESHOLD=2.5",
                "INKLING_MOE_TOP_K=5",
                "INKLING_MOE_CORE_K=3",
                "INKLING_MOE_TOP_P=0.90",
            ]
        ),
        encoding="utf-8",
    )

    s = reload_settings(env_path)
    try:
        assert s.env_file == env_path
        assert s.models_dir == Path(f"{tmp_path}/wts")
        assert s.data_dir == Path(f"{tmp_path}/datasets")
        assert s.results_dir == Path(f"{tmp_path}/out")
        assert s.model_repo == "custom/Inkling-Repo"
        # Sub-paths automatically derive from INKLING_MODELS_DIR / INKLING_DATA_DIR
        assert s.local_model_dir == Path(f"{tmp_path}/wts/VisualInference--Inkling-2-Mini-MLX-3bit")
        assert s.distill_cache_dir == Path(f"{tmp_path}/datasets/dflash2_distill_cache")
        assert s.distill_out_dir == Path(f"{tmp_path}/wts/inkling2-dflash2-zhtw")
        assert s.chunk_size == 1024
        assert s.use_fused_kernels is False
        assert s.dense_bits == 4
        assert s.head_bits == 4
        assert s.draft_mode == "dflash2"
        assert s.adaptive_draft is True
        assert s.min_tau_threshold == 2.5
        assert s.moe_top_k == 5
        assert s.moe_core_top_k == 3
        assert s.moe_top_p == 0.90
    finally:
        reload_settings(tmp_path / "none.env")


def test_env_precedence_shell_over_dotenv(tmp_path: Path, monkeypatch) -> None:
    _clear_inkling_env(monkeypatch)
    env_path = tmp_path / ".env"
    env_path.write_text(
        "INKLING_MOE_TOP_K=5\nINKLING_DENSE_BITS=4\nINKLING_MODEL_REPO=dotenv/model\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("INKLING_MOE_TOP_K", "6")
    monkeypatch.setenv("INKLING_MODEL_REPO", "shell/model")

    s = Settings.load(env_file=env_path)
    assert s.moe_top_k == 6
    assert s.model_repo == "shell/model"
    assert s.dense_bits == 4


def test_cli_parser_reads_env_and_cli_overrides(tmp_path: Path, monkeypatch) -> None:
    from inkling_turbo.cli import build_parser

    _clear_inkling_env(monkeypatch)
    env_path = tmp_path / ".env"
    env_path.write_text(
        "\n".join(
            [
                "INKLING_MODEL_REPO=env/model-3bit",
                "INKLING_DENSE_BITS=4",
                "INKLING_ADAPTIVE_DRAFT=true",
                "INKLING_USE_FUSED_KERNELS=true",
                "INKLING_MOE_TOP_K=5",
                "INKLING_MOE_CORE_K=3",
                f"INKLING_RESULTS_DIR={tmp_path}/res",
            ]
        ),
        encoding="utf-8",
    )
    s = Settings.load(env_file=env_path)
    parser = build_parser(s)

    args_default = parser.parse_args(["bench"])
    assert args_default.model == "env/model-3bit"
    assert args_default.dense_bits == 4
    assert args_default.adaptive_draft is True
    assert args_default.fuse is True
    assert args_default.moe_top_k == 5
    assert args_default.moe_core_k == 3
    assert args_default.out == Path(f"{tmp_path}/res/phase1_baseline")

    args_override = parser.parse_args(
        ["bench", "--model", "cli/model", "--no-fuse", "--no-adaptive-draft", "--moe-top-k", "8"]
    )
    assert args_override.model == "cli/model"
    assert args_override.fuse is False
    assert args_override.adaptive_draft is False
    assert args_override.moe_top_k == 8
