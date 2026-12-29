# SPDX-License-Identifier: Apache-2.0
"""Configuration dataclasses for Inkling-2-Mini (inkling2_loop) and runtime options."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Optional


@dataclass(frozen=True)
class LoopConfig:
    core_start: int = 6
    core_end: int = 18
    num_passes: int = 3
    gate_rank: int = 64
    is_varloop: bool = False


@dataclass
class TextConfig:
    model_type: str = "inkling2_loop_text"
    hidden_size: int = 2304
    num_hidden_layers: int = 24
    vocab_size: int = 201024
    unpadded_vocab_size: Optional[int] = 200058
    rms_norm_eps: float = 1e-6
    max_position_embeddings: int = 1048576
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    swa_num_attention_heads: int = 24
    swa_num_key_value_heads: int = 8
    swa_head_dim: int = 128
    sliding_window_size: int = 1024
    local_layer_ids: Optional[list[int]] = None
    layer_types: Optional[list[str]] = None
    d_rel: int = 16
    rel_extent: int = 1024
    log_scaling_n_floor: Optional[int] = 8192
    log_scaling_alpha: float = 0.1
    sconv_kernel_size: int = 4
    intermediate_size: int = 1152
    n_routed_experts: int = 128
    num_experts_per_tok: int = 8
    n_shared_experts: int = 0
    route_scale: float = 8.0
    use_gate_bias: bool = True
    qk_l2_clip_threshold: float = 22.627416997969522
    rel_l2_clip_threshold: float = 8.0
    n_layers_per_attn_res_block: int = 6
    attn_res_normalize_values: bool = True
    use_value_norm_no_gamma: bool = True
    mlp_gate_softcap: float = 4.0
    mlp_up_softcap: float = 25.0
    final_logit_softcapping: float = 30.0
    loop_config: Optional[LoopConfig] = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TextConfig":
        valid_fields = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        if "loop_config" in filtered and isinstance(filtered["loop_config"], dict):
            filtered["loop_config"] = LoopConfig(**filtered["loop_config"])
        return cls(**filtered)

    def __post_init__(self) -> None:
        if isinstance(self.loop_config, dict):
            self.loop_config = LoopConfig(**self.loop_config)
        if self.loop_config is None and self.model_type in ("inkling2_loop_text", "inkling2_loop"):
            self.loop_config = LoopConfig()

    @property
    def loop_start(self) -> int:
        return self.loop_config.core_start if self.loop_config else 0

    @property
    def loop_end(self) -> int:
        return self.loop_config.core_end if self.loop_config else 0

    @property
    def num_passes(self) -> int:
        return self.loop_config.num_passes if self.loop_config else 1

    @property
    def gate_rank(self) -> int:
        return self.loop_config.gate_rank if self.loop_config else 0

    @property
    def num_loop_layers(self) -> int:
        return self.loop_end - self.loop_start

    @property
    def layer_indices(self) -> tuple[int, ...]:
        indices = tuple(range(self.num_hidden_layers))
        loop = self.loop_config
        if loop is None:
            return indices
        return (
            indices[: loop.core_start]
            + indices[loop.core_start : loop.core_end] * loop.num_passes
            + indices[loop.core_end :]
        )

    def layer_is_sliding(self, index: int) -> bool:
        if self.layer_types is not None:
            return self.layer_types[index] == "hybrid_sliding"
        if self.local_layer_ids is not None:
            return index in self.local_layer_ids
        return (index + 1) % 6 != 0


@dataclass
class VisionConfig:
    model_type: str = "inkling2_vision"
    hidden_size: int = 1024
    num_hidden_layers: int = 23
    num_attention_heads: int = 16
    mlp_ratio: float = 4.0
    intermediate_size: Optional[int] = None
    num_channels: int = 3
    native_patch_size: int = 20
    adapter_merge_size: int = 2
    posemb_grid_size: int = 32
    projection_hidden_dim: int = 4096
    projector_bias: bool = False
    text_hidden_size: int = 2304
    layer_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    layer_scale_init_value: float = 0.1
    hidden_act: str = "gelu"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VisionConfig":
        raw = dict(data)
        if "patch_size" in raw and "native_patch_size" not in raw:
            raw["native_patch_size"] = raw["patch_size"]
        if "spatial_merge_size" in raw and "adapter_merge_size" not in raw:
            raw["adapter_merge_size"] = raw["spatial_merge_size"]
        if isinstance(raw.get("rope_parameters"), dict) and "rope_theta" not in raw:
            raw["rope_theta"] = float(raw["rope_parameters"].get("rope_theta", 10000.0))
        valid_fields = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return cls(**filtered)

    def __post_init__(self) -> None:
        if self.intermediate_size is None:
            self.intermediate_size = int(self.hidden_size * self.mlp_ratio)

    @property
    def patch_size(self) -> int:
        return self.native_patch_size

    @property
    def spatial_merge_size(self) -> int:
        return self.adapter_merge_size


@dataclass
class Inkling2Config:
    model_type: str = "inkling2_loop"
    text_config: TextConfig = field(default_factory=TextConfig)
    vision_config: Optional[VisionConfig] = None
    eos_token_id: int = 200006
    image_token_id: int = 200054
    quantization: Optional[dict[str, Any]] = None
    quantization_config: Optional[dict[str, Any]] = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Inkling2Config":
        text_data = data.get("text_config", data)
        text_cfg = TextConfig.from_dict(text_data)
        vision_raw = data.get("vision_config")
        vision_cfg = VisionConfig.from_dict(vision_raw) if isinstance(vision_raw, dict) else None
        return cls(
            model_type=data.get("model_type", "inkling2_loop"),
            text_config=text_cfg,
            vision_config=vision_cfg,
            eos_token_id=data.get("eos_token_id", 200006),
            image_token_id=data.get("image_token_id", 200054),
            quantization=data.get("quantization"),
            quantization_config=data.get("quantization_config"),
        )


@dataclass
class RuntimeConfig:
    """Feature toggles for Phase 1-3 optimizations."""

    chunk_size: int = 2048
    use_fused_kernels: bool = True
    dense_bits: Optional[int] = None
    head_bits: Optional[int] = None
    moe_top_k: int = 8
    moe_core_top_k: Optional[int] = None
    moe_pass3_top_k: Optional[int] = None
    moe_top_p: Optional[float] = None
    moe_min_k: int = 2
    dynamic_moe_core_k: bool = True
    moe_high_effort_core_k: Optional[int] = None
    varloop_mode: str = "off"
    varloop_cos_thresh: float = 0.72
    varloop_pass3_k: int = 0
    varloop_max_passes: int = 3
    enable_early_exit: bool = False
    capture_target_layers: tuple[int, ...] = ()
    global_kv_mode: str = "fp16"
    global_kv_sparse_budget: int = 0
    swa_kv_dtype: str = "bf16"
    profile: bool = False

    def for_reasoning_effort(self, reasoning_effort: str | float | None) -> "RuntimeConfig":
        """Return an effort-adapted RuntimeConfig with 3-tier MoE core escalation:
        - `none / minimal / low / medium` (< 0.75): keep base `moe_core_top_k` (e.g. 4, max speed)
        - `high` (0.75..0.94): step up to `moe_high_effort_core_k` or `min(top_k, core_k + 1)` (e.g. 5)
        - `xhigh / max` (>= 0.95): step up to full native `moe_top_k` (e.g. 6, lossless precision)
        """
        if not self.dynamic_moe_core_k or self.moe_core_top_k is None:
            return self
        tier = "base"
        if isinstance(reasoning_effort, (int, float)):
            val = float(reasoning_effort)
            if val >= 0.95:
                tier = "xhigh"
            elif val >= 0.75:
                tier = "high"
        elif isinstance(reasoning_effort, str):
            norm = reasoning_effort.strip().lower()
            if norm in ("xhigh", "max"):
                tier = "xhigh"
            elif norm == "high":
                tier = "high"
        if tier == "base":
            return self
        if tier == "xhigh":
            target_k = int(self.moe_top_k)
        else:
            target_k = (
                int(self.moe_high_effort_core_k)
                if self.moe_high_effort_core_k is not None
                else min(int(self.moe_top_k), int(self.moe_core_top_k) + 1)
            )
            target_k = max(int(self.moe_core_top_k), min(int(self.moe_top_k), target_k))
        if target_k == self.moe_core_top_k:
            return self
        return replace(self, moe_core_top_k=target_k)
