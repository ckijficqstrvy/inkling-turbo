# SPDX-License-Identifier: Apache-2.0
"""Single-GPU-thread Iteration-Level Continuous Batching Scheduler for Inkling-2-Mini.

Supports two master serving modes behind one unified interface:
  - `solo_turbo`: Zero-overhead B=1 fast path with DFlash 2 speculative decoding,
    PrefixCacheManager, and instant `/internal/cancel` support.
  - `multi_user`: Iteration-level continuous batching over `HybridPagedKVPool` +
    0-Copy 64-token `RadixPrefixTree`, featuring:
      * DRR Fair Queue across tenants
      * Configurable Batch Coalescing Window (`0..3000 ms`, early exit when full)
      * Single-Flight Prefix Deduplication (thundering-herd protection)
      * Anti-Head-of-Line SJF-aware Interleaved Chunked Prefill + Batched Decode
      * Instant Cancellation (<1 step, zero zombie GPU work)
      * OOM Soft/Hard Watermark Guard + Seamless Recompute-on-Resume Preemption
"""

from __future__ import annotations

import collections
import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import numpy as np

from .config import RuntimeConfig
from .detokenizer import IncrementalDetokenizer, render_chat_prompt_fast
from .dflash2 import DFlash2DraftModel, trim_draft_cache
from .dialect import extract_message_images
from .generate import (
    END_MESSAGE_ID,
    STOP_TOKEN_IDS,
    GenerationResult,
    _expand_image_tokens,
    _get_rss_gib,
    sample_next_token,
    stream_generate,
)
from .hardware_profile import AutoBudget, compute_auto_budget
from .loader import LoadedBundle
from .paged_cache import (
    HybridPagedKVPool,
    KVPoolExhaustedError,
    PAGE_SIZE,
    PagedSequenceState,
    build_decode_context,
    build_prefill_context,
    build_verify_context,
    chain_hash_blocks,
    commit_paged_verify,
)
from .effort_router import route_reasoning_effort
from .prefix_cache import PrefixCacheManager, find_system_prefix_boundary
from .self_router import ModelSelfRouter, SelfRouteResult
from .speculative import (
    SpeculativeStats,
    _choose_adaptive_verify_len,
    _compact_rejection_sample,
    stream_speculative_generate,
)
from .uncertainty import UncertaintyEscalator, logits_top1_probs
from .vision import (
    build_chunk_inputs_embeds,
    decode_image_bytes,
    decode_image_uri,
    preprocess_images,
)

log = logging.getLogger(__name__)


@dataclass
class PreparedPrompt:
    """CPU-preprocessed prompt payload (computed outside the GPU thread)."""

    prompt_ids: list[int]
    block_hashes: list[bytes]
    pixel_values: Optional[mx.array] = None
    image_grid_thw: Optional[np.ndarray] = None
    has_images: bool = False


def prepare_prompt_cpu(
    bundle: LoadedBundle,
    messages: list[dict[str, Any]],
    *,
    reasoning_effort: str | float = "none",
    tools: Optional[list[dict[str, Any]]] = None,
    vision_max_side: int = 1280,
    allow_local_image_paths: bool = False,
) -> PreparedPrompt:
    """Render Jinja2 template, tokenize, hash blocks, and preprocess images on CPU threads."""
    prompt_text = render_chat_prompt_fast(
        bundle.chat_template, messages, reasoning_effort=reasoning_effort, tools=tools
    )
    prompt_ids = bundle.tokenizer.encode(prompt_text).ids
    image_uris = extract_message_images(messages)
    if not image_uris:
        return PreparedPrompt(
            prompt_ids=prompt_ids,
            block_hashes=chain_hash_blocks(prompt_ids[:-1]) if len(prompt_ids) > 1 else [],
        )

    if bundle.vision is None or bundle.config.vision_config is None:
        raise ValueError(
            "vision_disabled: 引擎目前未啟用視覺模組，請在控制台開啟「接入視覺模組」或加上 --vision 後重啟引擎。"
        )
    vc = bundle.config.vision_config
    decoded_imgs = [
        decode_image_bytes(decode_image_uri(uri, allow_local_paths=allow_local_image_paths))
        for uri in image_uris
    ]
    pixel_values, image_grid_thw = preprocess_images(
        decoded_imgs,
        patch_size=vc.native_patch_size,
        merge_size=vc.adapter_merge_size,
        max_side=vision_max_side,
    )
    expanded_ids = _expand_image_tokens(
        prompt_ids, image_grid_thw, int(bundle.config.image_token_id)
    )
    return PreparedPrompt(
        prompt_ids=expanded_ids,
        block_hashes=[],  # Do not share vision token embeddings across distinct images via text hash
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        has_images=True,
    )


@dataclass
class ScheduledRequest:
    """Thread-safe handle connecting an HTTP handler thread with the single GPU scheduler thread."""

    req_id: str
    tenant_id: str
    messages: list[dict[str, Any]]
    prepared: PreparedPrompt
    max_tokens: int = 1024
    temperature: float = 0.0
    top_p: float = 0.95
    reasoning_effort: str | float = "none"
    tools: Optional[list[dict[str, Any]]] = None
    stop_on_end_message: bool = True
    skip_special_tokens: bool = False
    priority: int = 0
    submitted_at: float = field(default_factory=time.perf_counter)

    # Thread-safe communication channels
    out_queue: queue.Queue[tuple[str, Any]] = field(default_factory=lambda: queue.Queue(maxsize=512))
    cancel_event: threading.Event = field(default_factory=threading.Event)

    # GPU-thread-only execution state
    seq: Optional[PagedSequenceState] = None
    active_prompt_ids: list[int] = field(default_factory=list)
    kv_tokens: list[int] = field(default_factory=list)  # Exact tokens written into KV (len == seq.seq_len)
    prefill_pos: int = 0
    prefill_total_prompt: int = 0
    cached_prompt_tokens: int = 0
    prefill_started_at: float = 0.0
    prefill_time_s: float = 0.0
    first_token_at: float = 0.0
    generated_ids: list[int] = field(default_factory=list)
    next_token_id: int = -1
    detokenizer: Optional[IncrementalDetokenizer] = None
    image_embeds: Optional[mx.array] = None
    img_cursor: int = 0
    # Prefix checkpoint / Single-Flight coordination
    sf_target_pos: Optional[int] = None
    sf_target_hash: Optional[bytes] = None
    sys_boundary_pos: Optional[int] = None
    preempt_count: int = 0
    finished: bool = False
    # Low-concurrency (B=1) paged speculative decoding state
    draft_cache: Optional[list[Any]] = None
    draft_hidden: Optional[mx.array] = None
    spec_stats: Optional[SpeculativeStats] = None
    spec_ewma_tau: float = 8.0
    spec_slow_streak: int = 0
    spec_fallback_1tok: bool = False
    # Keyword-free live target-logit uncertainty escalator (K=4 -> K=5 -> K=6 mid-request)
    escalator: Optional[UncertaintyEscalator] = None


class ContinuousBatchingScheduler:
    """Single-GPU-thread scheduler powering both `solo_turbo` and `multi_user` modes."""

    def __init__(
        self,
        bundle: LoadedBundle,
        *,
        runtime: RuntimeConfig,
        serving_mode: str = "solo_turbo",
        draft: Optional[DFlash2DraftModel] = None,
        draft_gib: float = 0.0,
        draft_head_bits: Optional[int] = None,
        block_size: int = 8,
        adaptive_draft: bool = True,
        min_tau_threshold: float = 2.3,
        adaptive_verify: str = "roofline",
        verify_min_p: float = 0.35,
        verify_conf_power: float = 1.0,
        draft_max_ctx: int = 0,
        max_context: int = 262144,
        vision_max_side: int = 1280,
        prefix_cache_enabled: bool = True,
        prefix_cache_max_gib: float = 2.0,
        max_batch_size: int = 0,
        kv_pool_gib: float = 0.0,
        coalesce_window_ms: int = 40,
        prefill_token_budget: int = 0,
        swa_kv_dtype: str = "bf16",
        disk_kv_cache: bool = True,
        disk_kv_max_gib: float = 24.0,
        disk_offload_dir: Optional[str | Path] = None,
    ) -> None:
        self.bundle = bundle
        self.runtime = runtime
        self.serving_mode = (
            "multi_user" if str(serving_mode).strip().lower() == "multi_user" else "solo_turbo"
        )
        self.draft = draft
        self.draft_head_bits = draft_head_bits
        if self.draft is not None and hasattr(self.draft, "bind"):
            self.draft.bind(bundle.model, draft_head_bits=self.draft_head_bits)
        self.block_size = int(block_size)
        self.adaptive_draft = bool(adaptive_draft)
        self.min_tau_threshold = float(min_tau_threshold)
        self.adaptive_verify = str(adaptive_verify)
        self.verify_min_p = float(verify_min_p)
        self.verify_conf_power = float(verify_conf_power)
        self.draft_max_ctx = int(draft_max_ctx)
        self.max_context = int(max_context)
        self.vision_max_side = int(vision_max_side)
        self.prefix_cache_enabled = bool(prefix_cache_enabled)

        self.budget: AutoBudget = compute_auto_budget(
            serving_mode=self.serving_mode,
            weights_gib=max(1.0, bundle.weights_gb + bundle.vision_gb + max(0.0, float(draft_gib))),
            override_max_batch=max_batch_size if max_batch_size > 0 else None,
            override_kv_pool_gib=kv_pool_gib if kv_pool_gib > 0 else None,
            override_prefix_cache_gib=prefix_cache_max_gib if prefix_cache_max_gib > 0 else None,
        )
        self.max_batch_size = self.budget.max_batch_size
        self.coalesce_window_ms = max(0, min(3000, int(coalesce_window_ms)))
        # Keep chunk size crisp for anti-HoL responsiveness (512 on <=32G, 2048 on >=64G)
        default_pf_budget = 512 if self.budget.ram_total_gib <= 32.0 else 2048
        self.prefill_token_budget = (
            max(128, int(prefill_token_budget)) if prefill_token_budget > 0 else default_pf_budget
        )
        swa_norm = str(swa_kv_dtype or "auto").strip().lower()
        if swa_norm == "auto":
            self.swa_kv_dtype = self.budget.swa_kv_dtype
        else:
            self.swa_kv_dtype = "int8" if swa_norm == "int8" else "bf16"

        # Apply dynamic MLX buffer cache limit tailored to host RAM
        mx.set_cache_limit(self.budget.mlx_cache_limit_bytes)

        # Allocate mode-appropriate KV cache backend
        self.prefix_cache: Optional[PrefixCacheManager] = None
        self.kv_pool: Optional[HybridPagedKVPool] = None
        if self.serving_mode == "multi_user":
            offload_path = (
                (disk_offload_dir or Path("/tmp/inkling-turbo-kv-offload"))
                if disk_kv_cache
                else None
            )
            self.kv_pool = HybridPagedKVPool(
                bundle.model.config,
                max_slots=self.max_batch_size,
                kv_pool_gib=self.budget.kv_pool_gib,
                prefix_cache_max_gib=self.budget.prefix_cache_max_gib,
                swa_kv_dtype=self.swa_kv_dtype,
                sparse_budget=int(runtime.global_kv_sparse_budget),
                disk_offload_dir=offload_path,
                disk_kv_max_gib=disk_kv_max_gib,
            )
        elif self.prefix_cache_enabled:
            self.prefix_cache = PrefixCacheManager(max_gib=self.budget.prefix_cache_max_gib)

        # Thread-safe submission / cancellation / control state
        self._cond = threading.Condition()
        self._shutdown = False
        self._clear_cache_event: Optional[threading.Event] = None
        self._clear_cache_result: int = 0
        self.self_router = ModelSelfRouter(bundle)
        self._classify_queue: collections.deque[
            tuple[dict[str, Any], threading.Event, list[Any]]
        ] = collections.deque()

        # DRR Fair Queue state (protected by self._cond)
        self._waiting_by_tenant: dict[str, collections.deque[ScheduledRequest]] = {}
        self._tenant_ring: collections.deque[str] = collections.deque()
        self._all_requests: dict[str, ScheduledRequest] = {}
        self._pre_cancelled: dict[str, float] = {}

        # GPU-thread-only active queues
        self._prefilling: list[ScheduledRequest] = []
        self._active_decode: list[ScheduledRequest] = []
        self._in_flight_sf: dict[bytes, ScheduledRequest] = {}
        self._sf_waiters: dict[bytes, list[ScheduledRequest]] = {}

        # Telemetry (read from HTTP threads via _stats_lock)
        self._stats_lock = threading.Lock()
        self.current_phase = "idle"
        self.active_request_summary: Optional[dict[str, Any]] = None
        self.active_batch_size = 0
        self.queue_depth = 0
        self.prefilling_count = 0
        self.single_flight_saves_total = 0
        self.preemptions_total = 0
        self.cancelled_total = 0
        self.coalesced_batches_total = 0

        self._gpu_thread = threading.Thread(
            target=self._scheduler_loop,
            name=f"inkling-gpu-scheduler-{self.serving_mode}",
            daemon=True,
        )
        self._gpu_thread.start()

    # ------------------------------------------------------------------
    # Public Thread-Safe API (Called by HTTP Handler Threads)
    # ------------------------------------------------------------------

    def submit(self, req: ScheduledRequest) -> None:
        """Enqueue a CPU-preprocessed request onto the DRR Fair Queue."""
        if len(req.prepared.prompt_ids) > self.max_context:
            raise ValueError(
                f"Prompt length ({len(req.prepared.prompt_ids)}) exceeds max_context ({self.max_context})"
            )
        if not req.prepared.prompt_ids:
            raise ValueError("Prompt tokenized to 0 tokens")
        with self._cond:
            if self._shutdown:
                raise RuntimeError("Scheduler is shutting down")
            if req.req_id in self._pre_cancelled:
                self._pre_cancelled.pop(req.req_id, None)
                req.cancel_event.set()
                req.finished = True
                with self._stats_lock:
                    self.cancelled_total += 1
                self._emit(req, ("cancelled", "pre_cancelled"))
                return
            if len(self._all_requests) >= self.budget.max_queued_requests:
                raise RuntimeError(
                    f"Server queue full ({self.budget.max_queued_requests} queued/active requests)"
                )
            tid = req.tenant_id or "default"
            q = self._waiting_by_tenant.get(tid)
            if q is None:
                q = collections.deque()
                self._waiting_by_tenant[tid] = q
                self._tenant_ring.append(tid)
            q.append(req)
            self._all_requests[req.req_id] = req
            self._sync_queue_depth_locked()
            self._cond.notify_all()

    def cancel(self, req_id: str) -> bool:
        """Instantly signal cancellation for a queued, prefilling, decoding, or in-transit request."""
        now = time.monotonic()
        with self._cond:
            req = self._all_requests.get(req_id)
            if req is None:
                # Client disconnected while request was still in CPU prompt preprocessing!
                # Record a short TTL tombstone so submit() immediately drops it (zero zombies!).
                self._pre_cancelled[req_id] = now
                if len(self._pre_cancelled) > 256:
                    cutoff = now - 60.0
                    self._pre_cancelled = {k: v for k, v in self._pre_cancelled.items() if v >= cutoff}
                return True
            req.cancel_event.set()
            self._cond.notify_all()
            return True

    def clear_cache(self, timeout_s: float = 3.0) -> tuple[bool, int]:
        """Request GPU thread to clear idle prefix cache pages safely."""
        ev = threading.Event()
        with self._cond:
            if self.active_batch_size > 0 and self.serving_mode == "solo_turbo":
                return False, 0
            self._clear_cache_event = ev
            self._cond.notify_all()
        if not ev.wait(timeout=timeout_s):
            return False, 0
        return True, self._clear_cache_result

    def classify_effort(
        self,
        messages: list[dict[str, Any]] | None,
        *,
        has_tools: bool = False,
        mode: str = "plain",
        sticky_effort: Optional[str] = None,
        failure_count: int = 0,
        timeout_s: float = 1.2,
    ) -> SelfRouteResult:
        """Run 1-token model self-routing on the single GPU thread with instant heuristic fallback."""
        t0 = time.perf_counter()
        ev = threading.Event()
        out_box: list[Any] = []
        payload = {
            "messages": messages,
            "has_tools": bool(has_tools),
            "mode": str(mode or "plain"),
            "sticky_effort": sticky_effort,
            "failure_count": int(failure_count),
        }
        with self._cond:
            if self._shutdown:
                eff, reason = route_reasoning_effort(
                    messages,
                    has_tools=has_tools,
                    mode=mode,
                    sticky_effort=sticky_effort,
                    failure_count=failure_count,
                )
                return SelfRouteResult(
                    effort=eff,
                    reason=reason,
                    probs=(0.0, 0.0, 0.0, 0.0, 0.0),
                    expected_score=0.0,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    source="heuristic_fallback",
                )
            self._classify_queue.append((payload, ev, out_box))
            self._cond.notify_all()

        if ev.wait(timeout=timeout_s) and out_box:
            res = out_box[0]
            if isinstance(res, SelfRouteResult):
                return res

        eff, reason = route_reasoning_effort(
            messages,
            has_tools=has_tools,
            mode=mode,
            sticky_effort=sticky_effort,
            failure_count=failure_count,
        )
        return SelfRouteResult(
            effort=eff,
            reason=reason,
            probs=(0.0, 0.0, 0.0, 0.0, 0.0),
            expected_score=0.0,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            source="heuristic_fallback",
        )

    def _drain_classify_queue(self) -> None:
        """Execute queued 1-token self-routing jobs on the GPU thread."""
        while True:
            with self._cond:
                if not self._classify_queue:
                    return
                payload, ev, out_box = self._classify_queue.popleft()
            try:
                res = self.self_router.classify(
                    payload["messages"],
                    has_tools=payload["has_tools"],
                    mode=payload["mode"],
                    sticky_effort=payload["sticky_effort"],
                    failure_count=payload["failure_count"],
                )
                out_box.append(res)
            except Exception as exc:
                log.debug("ModelSelfRouter failed, falling back to heuristic: %s", exc)
            finally:
                ev.set()

    def shutdown(self) -> None:
        with self._cond:
            self._shutdown = True
            for req in self._all_requests.values():
                req.cancel_event.set()
            self._cond.notify_all()
        self._gpu_thread.join(timeout=5.0)
        if self.kv_pool is not None:
            self.kv_pool.close()

    def telemetry(self) -> dict[str, Any]:
        with self._stats_lock:
            pool_stats = self.kv_pool.stats() if self.kv_pool is not None else None
            return {
                "serving_mode": self.serving_mode,
                "max_batch_size": self.max_batch_size,
                "coalesce_window_ms": self.coalesce_window_ms,
                "prefill_token_budget": self.prefill_token_budget,
                "active_batch": self.active_batch_size,
                "prefilling": self.prefilling_count,
                "queue_depth": self.queue_depth,
                "current_phase": self.current_phase,
                "active_request": dict(self.active_request_summary) if self.active_request_summary else None,
                "single_flight_saves_total": self.single_flight_saves_total,
                "preemptions_total": self.preemptions_total,
                "cancelled_total": self.cancelled_total,
                "coalesced_batches_total": self.coalesced_batches_total,
                "kv_pool_utilization": pool_stats["utilization"] if pool_stats else 0.0,
                "kv_pool": pool_stats,
                "auto_budget": self.budget.to_dict(),
            }

    # ------------------------------------------------------------------
    # Internal DRR Queue Helpers (Lock Held by Caller)
    # ------------------------------------------------------------------

    def _waiting_count_locked(self) -> int:
        return sum(len(q) for q in self._waiting_by_tenant.values())

    def _sync_queue_depth_locked(self) -> None:
        depth = self._waiting_count_locked() + sum(len(v) for v in self._sf_waiters.values())
        with self._stats_lock:
            self.queue_depth = depth

    def _pop_next_drr_locked(self) -> Optional[ScheduledRequest]:
        """Pop the highest-priority / next fair-queue tenant request."""
        if not self._tenant_ring:
            return None
        # First sweep for strictly higher-priority requests if any exist
        best_prio = None
        best_tid = None
        for tid in list(self._tenant_ring):
            q = self._waiting_by_tenant.get(tid)
            if not q:
                continue
            p = q[0].priority
            if best_prio is None or p > best_prio:
                best_prio = p
                best_tid = tid
        if best_prio is not None and best_prio > 0 and best_tid is not None:
            q = self._waiting_by_tenant[best_tid]
            req = q.popleft()
            if not q:
                del self._waiting_by_tenant[best_tid]
                self._tenant_ring.remove(best_tid)
            return req

        # Standard Deficit Round-Robin across tenants
        n = len(self._tenant_ring)
        for _ in range(n):
            tid = self._tenant_ring.popleft()
            q = self._waiting_by_tenant.get(tid)
            if not q:
                self._waiting_by_tenant.pop(tid, None)
                continue
            req = q.popleft()
            if q:
                self._tenant_ring.append(tid)
            else:
                del self._waiting_by_tenant[tid]
            return req
        return None

    def _requeue_front_locked(self, req: ScheduledRequest) -> None:
        tid = req.tenant_id or "default"
        q = self._waiting_by_tenant.get(tid)
        if q is None:
            q = collections.deque()
            self._waiting_by_tenant[tid] = q
            self._tenant_ring.appendleft(tid)
        q.appendleft(req)

    def _peek_all_waiting_locked(self) -> list[ScheduledRequest]:
        out: list[ScheduledRequest] = []
        for tid in self._tenant_ring:
            q = self._waiting_by_tenant.get(tid)
            if q:
                out.extend(q)
        return out

    def _remove_from_waiting_locked(self, req: ScheduledRequest) -> bool:
        tid = req.tenant_id or "default"
        q = self._waiting_by_tenant.get(tid)
        if q is None:
            return False
        try:
            q.remove(req)
        except ValueError:
            return False
        if not q:
            del self._waiting_by_tenant[tid]
            try:
                self._tenant_ring.remove(tid)
            except ValueError:
                pass
        return True

    def _emit(self, req: ScheduledRequest, event: tuple[str, Any]) -> None:
        try:
            req.out_queue.put_nowait(event)
        except queue.Full:
            # Blocking put with cancellation check so a slow SSE consumer never crashes GPU thread
            while not req.cancel_event.is_set():
                try:
                    req.out_queue.put(event, timeout=0.05)
                    return
                except queue.Full:
                    continue

    def _drop_request_record(self, req: ScheduledRequest) -> None:
        with self._cond:
            self._all_requests.pop(req.req_id, None)
            self._sync_queue_depth_locked()

    # ------------------------------------------------------------------
    # Main GPU Thread Loop
    # ------------------------------------------------------------------

    def _scheduler_loop(self) -> None:
        if self.serving_mode == "solo_turbo":
            self._solo_turbo_loop()
        else:
            self._multi_user_loop()

    # ==================================================================
    # Mode 1: Solo Turbo (B=1 DFlash 2 Fast Path — Zero Overhead!)
    # ==================================================================

    def _solo_turbo_loop(self) -> None:
        while True:
            self._drain_classify_queue()
            req: Optional[ScheduledRequest] = None
            with self._cond:
                while not self._shutdown:
                    if self._classify_queue:
                        break
                    if self._clear_cache_event is not None:
                        ev = self._clear_cache_event
                        self._clear_cache_event = None
                        self._clear_cache_result = (
                            self.prefix_cache.clear() if self.prefix_cache is not None else 0
                        )
                        mx.clear_cache()
                        ev.set()
                        continue
                    req = self._pop_next_drr_locked()
                    if req is not None:
                        self._sync_queue_depth_locked()
                        break
                    self._cond.wait(timeout=0.25)
                if self._shutdown:
                    return

            if req is None:
                continue
            if req.cancel_event.is_set():
                with self._stats_lock:
                    self.cancelled_total += 1
                self._emit(req, ("cancelled", None))
                self._drop_request_record(req)
                continue

            self._run_solo_turbo_request(req)

    def _run_solo_turbo_request(self, req: ScheduledRequest) -> None:
        with self._stats_lock:
            self.active_batch_size = 1
            self.current_phase = "prefill"
            self.active_request_summary = {
                "id": req.req_id,
                "started_at": time.time(),
                "generated_tokens": 0,
                "reasoning_effort": str(req.reasoning_effort),
            }
        try:
            # Encode vision embeddings on GPU thread if images present
            image_embeds: Optional[mx.array] = None
            if req.prepared.has_images and req.prepared.pixel_values is not None:
                assert self.bundle.vision is not None and req.prepared.image_grid_thw is not None
                image_embeds = self.bundle.vision(
                    req.prepared.pixel_values, req.prepared.image_grid_thw
                )
                mx.eval(image_embeds)
                req.prepared.pixel_values = None

            precomputed = (req.prepared.prompt_ids, image_embeds)

            def _on_progress(done_n: int, total_n: int) -> bool:
                with self._stats_lock:
                    if self.active_request_summary is not None:
                        self.active_request_summary["prefill_progress"] = f"{done_n}/{total_n}"
                self._emit(req, ("progress", (done_n, total_n)))
                return not req.cancel_event.is_set()

            if self.draft is not None:
                gen_iter = stream_speculative_generate(
                    self.bundle,
                    self.draft,
                    req.messages,
                    max_tokens=req.max_tokens,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    reasoning_effort=req.reasoning_effort,
                    block_size=self.block_size,
                    chunk_size=self.runtime.chunk_size,
                    stop_on_end_message=req.stop_on_end_message,
                    adaptive_draft=self.adaptive_draft,
                    min_tau_threshold=self.min_tau_threshold,
                    adaptive_verify=self.adaptive_verify,
                    verify_min_p=self.verify_min_p,
                    verify_conf_power=self.verify_conf_power,
                    draft_head_bits=self.draft_head_bits,
                    tools=req.tools,
                    skip_special_tokens=req.skip_special_tokens,
                    max_context=self.max_context,
                    cancel_event=req.cancel_event,
                    vision_max_side=self.vision_max_side,
                    prefix_cache=self.prefix_cache,
                    on_prefill_progress=_on_progress,
                    precomputed_prompt=precomputed,
                    draft_max_ctx=self.draft_max_ctx,
                )
            else:
                gen_iter = stream_generate(
                    self.bundle,
                    req.messages,
                    max_tokens=req.max_tokens,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    reasoning_effort=req.reasoning_effort,
                    chunk_size=self.runtime.chunk_size,
                    stop_on_end_message=req.stop_on_end_message,
                    tools=req.tools,
                    skip_special_tokens=req.skip_special_tokens,
                    max_context=self.max_context,
                    cancel_event=req.cancel_event,
                    vision_max_side=self.vision_max_side,
                    prefix_cache=self.prefix_cache,
                    on_prefill_progress=_on_progress,
                    precomputed_prompt=precomputed,
                )

            gen_toks = 0
            for tok_id, piece, res in gen_iter:
                if res is not None:
                    self._emit(req, ("done", res))
                    break
                gen_toks += 1
                with self._stats_lock:
                    self.current_phase = "decode"
                    if self.active_request_summary is not None:
                        self.active_request_summary["generated_tokens"] = gen_toks
                self._emit(req, ("token", (tok_id, piece)))
                if req.cancel_event.is_set():
                    with self._stats_lock:
                        self.cancelled_total += 1
                    break
        except Exception as exc:
            self._emit(req, ("error", exc))
        finally:
            self._drop_request_record(req)
            with self._stats_lock:
                self.active_batch_size = 0
                self.current_phase = "idle"
                self.active_request_summary = None

    # ==================================================================
    # Mode 2: Multi-User Continuous Batching (HybridPagedKVPool + Radix)
    # ==================================================================

    def _multi_user_loop(self) -> None:
        assert self.kv_pool is not None
        while True:
            # 1. Handle shutdown / 1-token self-routing / cache clear / idle wait + Coalescing Window
            self._drain_classify_queue()
            with self._cond:
                if self._clear_cache_event is not None:
                    ev = self._clear_cache_event
                    self._clear_cache_event = None
                    self._clear_cache_result = self.kv_pool.clear_prefix_cache()
                    mx.clear_cache()
                    ev.set()

                if not self._prefilling and not self._active_decode:
                    while (
                        not self._shutdown
                        and self._waiting_count_locked() == 0
                        and not self._sf_waiters
                        and not self._classify_queue
                    ):
                        if self._clear_cache_event is not None:
                            ev = self._clear_cache_event
                            self._clear_cache_event = None
                            self._clear_cache_result = self.kv_pool.clear_prefix_cache()
                            mx.clear_cache()
                            ev.set()
                            continue
                        with self._stats_lock:
                            self.current_phase = "idle"
                            self.active_batch_size = 0
                            self.prefilling_count = 0
                            self.active_request_summary = None
                        self._cond.wait(timeout=0.25)

                    if self._shutdown:
                        return

                    # Smart Coalescing Window when transitioning IDLE -> BUSY
                    if self.coalesce_window_ms > 0 and self._waiting_count_locked() < self.max_batch_size:
                        deadline = time.monotonic() + (self.coalesce_window_ms / 1000.0)
                        while not self._shutdown and self._waiting_count_locked() < self.max_batch_size:
                            rem = deadline - time.monotonic()
                            if rem <= 0:
                                break
                            self._cond.wait(timeout=rem)
                        if self._waiting_count_locked() >= 2:
                            with self._stats_lock:
                                self.coalesced_batches_total += 1

                if self._shutdown:
                    self._cleanup_all_on_shutdown()
                    return

            # 2. Instant Cancellation Sweep (zero zombie GPU work!)
            self._sweep_cancellations()

            # 3. Admit new requests from DRR Fair Queue (with Single-Flight + Soft Watermark)
            self._admit_waiting_requests()

            # 4. Update telemetry snapshot
            self._update_active_telemetry()

            # 5. Interleaved Chunked Prefill (1 chunk of shortest remaining prompt)
            did_prefill = False
            if self._prefilling:
                did_prefill = self._step_one_prefill_chunk()

            # 6. Continuous Batched Decode across ALL active sequences
            if self._active_decode:
                has_short_pf = any(
                    (len(r.active_prompt_ids) - r.prefill_pos) <= 256 for r in self._prefilling
                )
                # Fast join for short/cached suffixes (burst=1), smooth streaming during long prefills (burst=6)
                decode_burst = 1 if (not self._prefilling or has_short_pf) else 6
                for _ in range(decode_burst):
                    self._sweep_cancellations()
                    if not self._active_decode:
                        break
                    self._step_decode_batch()
            elif not did_prefill and not self._prefilling:
                # Avoid busy spin if waiting on OOM watermark or single-flight release
                time.sleep(0.002)

    def _update_active_telemetry(self) -> None:
        n_dec = len(self._active_decode)
        n_pf = len(self._prefilling)
        phase = "decode" if (n_dec > 0 and n_pf == 0) else ("mixed" if (n_dec > 0 and n_pf > 0) else ("prefill" if n_pf > 0 else "idle"))
        lead = self._active_decode[0] if self._active_decode else (self._prefilling[0] if self._prefilling else None)
        summary = (
            {
                "id": lead.req_id,
                "started_at": time.time(),
                "active_batch": n_dec + n_pf,
                "generated_tokens": len(lead.generated_ids),
                "reasoning_effort": str(lead.reasoning_effort),
            }
            if lead is not None
            else None
        )
        with self._stats_lock:
            self.active_batch_size = n_dec + n_pf
            self.prefilling_count = n_pf
            self.current_phase = phase
            self.active_request_summary = summary

    def _release_single_flight_waiters(self, target_hash: bytes, *, leader_succeeded: bool) -> None:
        self._in_flight_sf.pop(target_hash, None)
        waiters = self._sf_waiters.pop(target_hash, None)
        if not waiters:
            return
        with self._cond:
            for w in reversed(waiters):
                if w.cancel_event.is_set():
                    with self._stats_lock:
                        self.cancelled_total += 1
                    self._emit(w, ("cancelled", None))
                    self._all_requests.pop(w.req_id, None)
                    continue
                if leader_succeeded:
                    with self._stats_lock:
                        self.single_flight_saves_total += 1
                self._requeue_front_locked(w)
            self._sync_queue_depth_locked()

    def _abort_request(self, req: ScheduledRequest, *, reason: str = "cancelled", err: Optional[Exception] = None) -> None:
        assert self.kv_pool is not None
        if req.sf_target_hash is not None and self._in_flight_sf.get(req.sf_target_hash) is req:
            self._release_single_flight_waiters(req.sf_target_hash, leader_succeeded=False)
            req.sf_target_hash = None
            req.sf_target_pos = None
        if req.seq is not None:
            self.kv_pool.release_sequence(req.seq)
            req.seq = None
        req.image_embeds = None
        req.finished = True
        if err is not None:
            self._emit(req, ("error", err))
        else:
            with self._stats_lock:
                self.cancelled_total += 1
            self._emit(req, ("cancelled", reason))
        self._drop_request_record(req)

    def _sweep_cancellations(self) -> None:
        # 1. Sweep waiting queue
        with self._cond:
            for tid in list(self._tenant_ring):
                q = self._waiting_by_tenant.get(tid)
                if not q:
                    continue
                kept: collections.deque[ScheduledRequest] = collections.deque()
                for req in q:
                    if req.cancel_event.is_set():
                        with self._stats_lock:
                            self.cancelled_total += 1
                        self._emit(req, ("cancelled", "queued"))
                        self._all_requests.pop(req.req_id, None)
                    else:
                        kept.append(req)
                if kept:
                    self._waiting_by_tenant[tid] = kept
                else:
                    del self._waiting_by_tenant[tid]
                    try:
                        self._tenant_ring.remove(tid)
                    except ValueError:
                        pass
            self._sync_queue_depth_locked()

        # 2. Sweep single-flight waiters
        for th in list(self._sf_waiters.keys()):
            waiters = self._sf_waiters[th]
            kept_w = []
            for w in waiters:
                if w.cancel_event.is_set():
                    with self._stats_lock:
                        self.cancelled_total += 1
                    self._emit(w, ("cancelled", "single_flight"))
                    self._drop_request_record(w)
                else:
                    kept_w.append(w)
            if kept_w:
                self._sf_waiters[th] = kept_w
            else:
                self._sf_waiters.pop(th, None)

        # 3. Sweep prefilling
        for req in list(self._prefilling):
            if req.cancel_event.is_set():
                self._prefilling.remove(req)
                self._abort_request(req, reason="prefill_cancelled")

        # 4. Sweep active decode
        for req in list(self._active_decode):
            if req.cancel_event.is_set():
                self._active_decode.remove(req)
                self._abort_request(req, reason="decode_cancelled")

    def _soft_oom_throttled(self) -> bool:
        assert self.kv_pool is not None
        active_cnt = len(self._prefilling) + len(self._active_decode)
        if active_cnt == 0:
            return False  # Always allow at least 1 request to make progress
        # Primary watermark: Global KV pool page utilization (since KV pool is already pre-allocated!)
        if self.kv_pool.utilization() >= self.budget.oom_soft_watermark:
            return True
        # Emergency wired-memory ceiling guard (only trigger near true OS limit >= 94%)
        try:
            active_gib = mx.get_active_memory() / (1024**3)
            if active_gib >= self.budget.wired_ceiling_gib * 0.94:
                return True
        except Exception:
            pass
        return False

    def _find_common_uncached_blocks(
        self, leader_hashes: list[bytes], cached_blocks: int, peers: list[ScheduledRequest]
    ) -> tuple[int, list[ScheduledRequest]]:
        """Detect shared uncached prefix (>= 2 blocks = 128 tokens) with peer waiting requests."""
        if len(leader_hashes) <= cached_blocks + 1 or not peers:
            return 0, []
        # Find longest common prefix >= 2 blocks (128 tokens) shared by at least one peer
        best_blocks = 0
        for p in peers:
            ph = p.prepared.block_hashes
            if not ph:
                continue
            lim = min(len(leader_hashes), len(ph))
            k = 0
            while k < lim and leader_hashes[k] == ph[k]:
                k += 1
            if k > cached_blocks and k >= 2 and k > best_blocks:
                best_blocks = k
        if best_blocks <= cached_blocks:
            return 0, []
        target_hash = leader_hashes[best_blocks - 1]
        matched_peers = [
            p
            for p in peers
            if len(p.prepared.block_hashes) >= best_blocks
            and p.prepared.block_hashes[best_blocks - 1] == target_hash
        ]
        return best_blocks, matched_peers

    def _admit_waiting_requests(self) -> None:
        assert self.kv_pool is not None
        while len(self._prefilling) + len(self._active_decode) < self.max_batch_size:
            if not self.kv_pool.free_slots or self._soft_oom_throttled():
                break

            with self._cond:
                req = self._pop_next_drr_locked()
                if req is None:
                    break
                if req.cancel_event.is_set():
                    with self._stats_lock:
                        self.cancelled_total += 1
                    self._emit(req, ("cancelled", "queued"))
                    self._all_requests.pop(req.req_id, None)
                    self._sync_queue_depth_locked()
                    continue

                # Check if an in-flight Single-Flight Leader is ALREADY prefilling this request's prefix!
                parked_hash: Optional[bytes] = None
                if req.prepared.block_hashes and self._in_flight_sf:
                    for bh in reversed(req.prepared.block_hashes):
                        if bh in self._in_flight_sf:
                            parked_hash = bh
                            break
                if parked_hash is not None:
                    self._sf_waiters.setdefault(parked_hash, []).append(req)
                    self._sync_queue_depth_locked()
                    continue

                peers = self._peek_all_waiting_locked()

            # Build active prompt tokens (including any already-generated tokens if resuming from preemption)
            if not req.active_prompt_ids:
                req.active_prompt_ids = list(req.prepared.prompt_ids)
                req.prefill_total_prompt = len(req.active_prompt_ids)
            if req.detokenizer is None:
                req.detokenizer = IncrementalDetokenizer(
                    self.bundle.tokenizer, skip_special_tokens=req.skip_special_tokens
                )

            try:
                seq = self.kv_pool.create_sequence(req.active_prompt_ids)
            except KVPoolExhaustedError:
                with self._cond:
                    self._requeue_front_locked(req)
                    self._sync_queue_depth_locked()
                break

            req.seq = seq
            req.prefill_pos = seq.seq_len
            req.kv_tokens = list(req.active_prompt_ids[: seq.seq_len])
            if req.preempt_count == 0:
                req.cached_prompt_tokens = seq.cached_tokens
            req.prefill_started_at = time.perf_counter()

            # Compute system prompt boundary (aligned down to 64-tok page boundary) for Radix caching
            if not req.prepared.has_images and len(req.active_prompt_ids) >= 256:
                raw_sys = find_system_prefix_boundary(req.active_prompt_ids, min_tokens=128)
                if raw_sys is not None and raw_sys >= PAGE_SIZE:
                    aligned_sys = (raw_sys // PAGE_SIZE) * PAGE_SIZE
                    if aligned_sys > req.prefill_pos and aligned_sys < len(req.active_prompt_ids):
                        req.sys_boundary_pos = aligned_sys

            # Single-Flight check: if waiting peers share an uncached prefix with `req`, park peers!
            if not req.prepared.has_images and req.prepared.block_hashes:
                cached_blocks = req.prefill_pos // PAGE_SIZE
                sf_blocks, matched_peers = self._find_common_uncached_blocks(
                    req.prepared.block_hashes, cached_blocks, peers
                )
                if sf_blocks > cached_blocks and matched_peers:
                    th = req.prepared.block_hashes[sf_blocks - 1]
                    if th not in self._in_flight_sf:
                        req.sf_target_pos = sf_blocks * PAGE_SIZE
                        req.sf_target_hash = th
                        self._in_flight_sf[th] = req
                        with self._cond:
                            parked: list[ScheduledRequest] = []
                            for mp in matched_peers:
                                if self._remove_from_waiting_locked(mp):
                                    parked.append(mp)
                            if parked:
                                self._sf_waiters[th] = parked
                            else:
                                self._in_flight_sf.pop(th, None)
                                req.sf_target_pos = None
                                req.sf_target_hash = None
                            self._sync_queue_depth_locked()

            self._prefilling.append(req)
            with self._cond:
                self._sync_queue_depth_locked()

    def _preempt_one_victim(self, exclude_req: Optional[ScheduledRequest] = None) -> bool:
        """Gracefully preempt the newest/lowest-priority sequence to relieve KV pool pressure."""
        assert self.kv_pool is not None
        candidates = [
            r for r in (self._active_decode + self._prefilling) if r is not exclude_req
        ]
        if not candidates:
            return False
        # Pick lowest priority, then newest submitted_at (protect long-running oldest requests!)
        candidates.sort(key=lambda r: (r.priority, -r.submitted_at))
        victim = candidates[0]
        if victim in self._active_decode:
            self._active_decode.remove(victim)
        elif victim in self._prefilling:
            self._prefilling.remove(victim)

        if victim.sf_target_hash is not None and self._in_flight_sf.get(victim.sf_target_hash) is victim:
            self._release_single_flight_waiters(victim.sf_target_hash, leader_succeeded=False)
            victim.sf_target_hash = None
            victim.sf_target_pos = None

        if victim.seq is not None:
            self.kv_pool.release_sequence(victim.seq)
            victim.seq = None
        # Recompute-on-resume: preserve already-streamed tokens in active_prompt_ids so stream stays seamless!
        victim.active_prompt_ids = list(victim.prepared.prompt_ids) + list(victim.generated_ids)
        victim.kv_tokens = []
        victim.prefill_pos = 0
        victim.next_token_id = -1
        victim.preempt_count += 1
        victim.image_embeds = None
        victim.img_cursor = 0

        with self._stats_lock:
            self.preemptions_total += 1
        with self._cond:
            self._requeue_front_locked(victim)
            self._sync_queue_depth_locked()
        mx.clear_cache()
        log.warning("Preempted req=%s (preempt_count=%d) to relieve KV pool pressure", victim.req_id, victim.preempt_count)
        return True

    def _req_runtime(self, req: ScheduledRequest) -> RuntimeConfig:
        if req.escalator is None:
            req.escalator = UncertaintyEscalator.from_runtime(self.runtime, req.reasoning_effort)
        return req.escalator.effective_runtime(self.runtime)

    def _step_one_prefill_chunk(self) -> bool:
        """Run ONE bounded prefill chunk (`<= prefill_token_budget`) of the highest-priority prefilling request."""
        assert self.kv_pool is not None
        if not self._prefilling:
            return False

        now = time.perf_counter()

        # SJF-aware anti-HoL selection:
        # 1) Single-Flight leaders go first so waiting peers wake up ASAP!
        # 2) Shortest remaining prefill tokens first (with gentle aging so huge prompts never starve)
        def _rank(r: ScheduledRequest) -> tuple[int, float]:
            is_sf_leader = 0 if (r.sf_target_pos is not None and r.prefill_pos < r.sf_target_pos) else 1
            rem = max(1, len(r.active_prompt_ids) - r.prefill_pos)
            age_s = max(0.0, now - r.submitted_at)
            eff_rem = rem - age_s * 400.0
            return (is_sf_leader, eff_rem)

        self._prefilling.sort(key=_rank)
        req = self._prefilling[0]
        assert req.seq is not None

        # Lazily encode vision embeddings on GPU thread right before first chunk
        if req.prepared.has_images and req.image_embeds is None and req.prepared.pixel_values is not None:
            try:
                assert self.bundle.vision is not None and req.prepared.image_grid_thw is not None
                req.image_embeds = self.bundle.vision(
                    req.prepared.pixel_values, req.prepared.image_grid_thw, use_cache=True
                )
                mx.eval(req.image_embeds)
                req.prepared.pixel_values = None
            except Exception as exc:
                self._prefilling.remove(req)
                self._abort_request(req, err=exc)
                return False

        total = len(req.active_prompt_ids)
        start = req.prefill_pos
        end = min(total, start + self.prefill_token_budget)

        # Split cleanly at Single-Flight target boundary or System Prompt boundary
        if req.sf_target_pos is not None and start < req.sf_target_pos < end:
            end = req.sf_target_pos
        if req.sys_boundary_pos is not None and start < req.sys_boundary_pos < end:
            end = req.sys_boundary_pos
        # Align intermediate chunks to PAGE_SIZE (64) when not reaching the end of prompt
        if end < total and (req.sf_target_pos is None or end != req.sf_target_pos) and (req.sys_boundary_pos is None or end != req.sys_boundary_pos):
            aligned = (end // PAGE_SIZE) * PAGE_SIZE
            if aligned > start:
                end = aligned

        chunk = req.active_prompt_ids[start:end]
        chunk_len = len(chunk)

        try:
            ctx = build_prefill_context(self.kv_pool, req.seq, chunk_len)
        except KVPoolExhaustedError:
            if self._preempt_one_victim(exclude_req=req):
                return False
            self._prefilling.remove(req)
            self._abort_request(req, err=KVPoolExhaustedError("KV pool exhausted during prefill"))
            return False

        eff_rt = self._req_runtime(req)
        try:
            image_token_id = int(self.bundle.config.image_token_id)
            hidden_limit = ((self.draft.config.sliding_window or 2048) - 1) if self.draft is not None else 0
            want_draft_capture = (
                self.draft is not None
                and len(self._prefilling) == 1
                and not self._active_decode
                and self.queue_depth == 0
                and not req.prepared.has_images
                and (self.draft_max_ctx <= 0 or total <= self.draft_max_ctx)
                # Only capture hidden states on chunks overlapping the last `hidden_limit` (2047) tokens:
                # eliminates 99.2% wasted capture/concat during 256K chunked prefill!
                and end > max(0, total - hidden_limit)
            )
            cap_ids = self.draft.config.target_layer_ids if (want_draft_capture and self.draft is not None) else None
            caps: Optional[list[mx.array]] = None
            if req.image_embeds is not None and image_token_id in chunk:
                chunk_embeds, req.img_cursor = build_chunk_inputs_embeds(
                    self.bundle.model.model.embed,
                    chunk,
                    req.image_embeds,
                    req.img_cursor,
                    image_token_id=image_token_id,
                )
                logits = self.bundle.model.forward_paged(
                    ctx, inputs_embeds=chunk_embeds, last_only=True, runtime_override=eff_rt
                )
            else:
                out_pf = self.bundle.model.forward_paged(
                    ctx,
                    input_ids=mx.array([chunk], dtype=mx.int32),
                    last_only=True,
                    capture_layer_ids=cap_ids,
                    runtime_override=eff_rt,
                )
                if cap_ids is not None:
                    logits, caps = out_pf  # type: ignore[misc]
                else:
                    logits = out_pf  # type: ignore[assignment]
            ctx.advance_seq_lens()
            if caps is not None and self.draft is not None:
                hidden_limit = (self.draft.config.sliding_window or 2048) - 1
                feat = mx.concatenate(caps, axis=-1)
                if req.draft_hidden is not None:
                    feat = mx.concatenate([req.draft_hidden, feat], axis=1)
                req.draft_hidden = feat[:, -hidden_limit:]
                mx.eval(logits, req.draft_hidden)
            else:
                mx.eval(logits)
            if chunk_len >= 256:
                mx.clear_cache()
        except Exception as exc:
            self._prefilling.remove(req)
            self._abort_request(req, err=exc)
            return False

        req.prefill_pos = end
        req.kv_tokens.extend(chunk)
        self._emit(req, ("progress", (end, total)))

        # Commit Single-Flight boundary and wake all waiting peers immediately!
        if req.sf_target_pos is not None and end == req.sf_target_pos and req.sf_target_hash is not None:
            self.kv_pool.commit_prefix_boundary(
                req.seq, req.active_prompt_ids[:end], capture_snapshot=True
            )
            th = req.sf_target_hash
            req.sf_target_pos = None
            req.sf_target_hash = None
            self._release_single_flight_waiters(th, leader_succeeded=True)

        # Commit System Prompt boundary for future Radix hits
        if req.sys_boundary_pos is not None and end == req.sys_boundary_pos:
            self.kv_pool.commit_prefix_boundary(
                req.seq, req.active_prompt_ids[:end], capture_snapshot=True
            )
            req.sys_boundary_pos = None

        # Finished prefill -> sample first token immediately and promote to active decode!
        if end >= total:
            self._prefilling.remove(req)
            req.image_embeds = None  # Free vision embeddings immediately
            if self.draft is not None and req.draft_hidden is not None:
                req.draft_cache = self.draft.make_cache()
                h_off = max(0, total - int(req.draft_hidden.shape[1]))
                for c in req.draft_cache:
                    c.offset = h_off
            now_done = time.perf_counter()
            req.prefill_time_s = max(1e-6, now_done - req.prefill_started_at)
            if req.first_token_at <= 0.0:
                req.first_token_at = now_done

            tok_arr = sample_next_token(logits, temperature=req.temperature, top_p=req.top_p)
            mx.eval(tok_arr)
            first_tok = int(tok_arr[0].item())
            self._handle_sampled_token(req, first_tok, is_first=True)
        return True

    @staticmethod
    def _prompt_lookup_propose(tokens: list[int], max_cand: int) -> Optional[list[int]]:
        """Zero-compute 4->3->2-gram suffix lookup over prompt + generated history."""
        n_seq = len(tokens)
        if max_cand <= 0 or n_seq < 5:
            return None
        # Search most recent match backwards (bounded window for O(1) latency)
        search_start = max(0, n_seq - 8192)
        for gram in (4, 3, 2):
            if gram == 2 and n_seq < 1024:
                continue
            if n_seq < gram + 3:
                continue
            needle = tokens[-gram:]
            # Walk backwards from n_seq - gram - 1 to search_start
            for pos in range(n_seq - gram - 1, search_start - 1, -1):
                if tokens[pos : pos + gram] == needle:
                    cand_start = pos + gram
                    cand_end = min(n_seq, cand_start + max_cand)
                    if cand_end > cand_start:
                        return tokens[cand_start:cand_end]
                    break
        return None

    def _step_decode_solo_speculative(self, req: ScheduledRequest) -> bool:
        """Run one speculative verify block (L<=8) in `multi_user` when B==1 and queue is empty."""
        assert self.kv_pool is not None and req.seq is not None
        rem_gen = req.max_tokens - len(req.generated_ids)
        rem_ctx = self.max_context - req.seq.seq_len
        eff_bs = min(self.block_size, rem_gen + 1, rem_ctx)
        if eff_bs <= 1 or req.cancel_event.is_set():
            return False

        # 1. Try zero-compute Prompt Lookup first (greedy)
        used_plookup = False
        draft_list: Optional[list[int]] = None
        draft_tokens: Optional[mx.array] = None
        draft_indices: Optional[mx.array] = None
        draft_probs: Optional[mx.array] = None

        if req.temperature <= 0.0:
            full_hist = req.kv_tokens + [req.next_token_id]
            pl_cand = self._prompt_lookup_propose(full_hist, min(eff_bs - 1, 7))
            if pl_cand:
                used_plookup = True
                draft_list = pl_cand
                draft_tokens = mx.array([pl_cand], dtype=mx.int32)

        # 2. Otherwise try DFlash 2 Draft v4 if primed and eligible
        if draft_tokens is None:
            if (
                self.draft is None
                or req.draft_cache is None
                or req.draft_hidden is None
                or req.spec_fallback_1tok
                or (self.draft_max_ctx > 0 and req.seq.seq_len > self.draft_max_ctx)
            ):
                return False
            mask_id = int(self.draft.config.mask_token_id)
            want_conf = self.adaptive_verify != "off" and not (
                req.spec_stats is not None and req.spec_stats.dflash_steps >= 1 and req.spec_ewma_tau >= 6.5
            )
            block = mx.array([[req.next_token_id] + [mask_id] * (eff_bs - 1)], dtype=mx.int32)
            draft_tokens, draft_indices, draft_probs = self.draft.propose(
                block,
                req.draft_hidden,
                req.draft_cache,
                req.temperature,
                logits_start=1,
                return_greedy_probs=want_conf,
            )
            trim_n = int(req.draft_cache[0].offset) - req.seq.seq_len
            if trim_n > 0:
                trim_draft_cache(req.draft_cache, trim_n)
            if want_conf and draft_probs is not None:
                if req.temperature <= 0.0:
                    sel_conf = mx.max(draft_probs, axis=-1)[0]
                else:
                    sel_conf = mx.sum(
                        draft_probs * (draft_indices == draft_tokens[..., None]), axis=-1
                    )[0]
                mx.eval(draft_tokens, sel_conf)
                conf_list = [float(x) for x in sel_conf.tolist()]
                chosen_bs = _choose_adaptive_verify_len(
                    conf_list,
                    mode=self.adaptive_verify,
                    min_p=self.verify_min_p,
                    conf_power=self.verify_conf_power,
                    max_len=eff_bs,
                    context_len=req.seq.seq_len,
                )
                if chosen_bs <= 1:
                    return False
                if chosen_bs < eff_bs:
                    if req.spec_stats is None:
                        req.spec_stats = SpeculativeStats(block_size=self.block_size)
                    req.spec_stats.truncated_steps += 1
                    req.spec_stats.saved_verify_tokens += eff_bs - chosen_bs
                    eff_bs = chosen_bs
                    keep_d = eff_bs - 1
                    draft_tokens = draft_tokens[:, :keep_d]
                    if draft_probs is not None:
                        draft_probs = draft_probs[:, :keep_d, :]
                    if draft_indices is not None:
                        draft_indices = draft_indices[:, :keep_d]
            else:
                mx.eval(draft_tokens)
            draft_list = [int(t) for t in draft_tokens[0].tolist()]

        assert draft_list is not None and draft_tokens is not None
        gamma = len(draft_list)
        verify_ids = [req.next_token_id] + draft_list
        verify_len = len(verify_ids)

        try:
            ctx = build_verify_context(self.kv_pool, req.seq, verify_len)
        except KVPoolExhaustedError:
            return False

        cap_ids = (
            self.draft.config.target_layer_ids
            if (self.draft is not None and req.draft_cache is not None)
            else None
        )
        eff_rt = self._req_runtime(req)
        try:
            out_v = self.bundle.model.forward_paged(
                ctx,
                input_ids=mx.array([verify_ids], dtype=mx.int32),
                last_only=False,
                capture_layer_ids=cap_ids,
                runtime_override=eff_rt,
            )
            if cap_ids is not None:
                v_logits, caps = out_v  # type: ignore[misc]
            else:
                v_logits, caps = out_v, None  # type: ignore[assignment]

            if req.temperature <= 0.0 or draft_probs is None or draft_indices is None:
                preds_arr = mx.argmax(v_logits[0], axis=-1)
                p1_arr = logits_top1_probs(v_logits[0])
                mx.eval(preds_arr, p1_arr)
                preds = [int(t) for t in preds_arr.tolist()]
                p1_list = [float(x) for x in p1_arr.tolist()]
                accepted = 0
                while accepted < gamma and preds[accepted] == draft_list[accepted]:
                    accepted += 1
                bonus = preds[accepted]
            else:
                p1_arr = logits_top1_probs(v_logits[0])
                accepted, bonus, draft_list = _compact_rejection_sample(
                    v_logits,
                    draft_tokens,
                    draft_probs,
                    draft_indices,
                    req.temperature,
                    req.top_p,
                )
                mx.eval(p1_arr)
                p1_list = [float(x) for x in p1_arr.tolist()]

            n_keep = accepted + 1
            if req.escalator is not None:
                req.escalator.observe_probs(
                    p1_list[:n_keep],
                    draft_tau=req.spec_ewma_tau if not used_plookup else None,
                )
            commit_paged_verify(ctx, n_keep)
            if caps is not None and req.draft_cache is not None and self.draft is not None:
                new_feat = mx.concatenate(caps, axis=-1)[:, :n_keep, :]
                if used_plookup and req.draft_hidden is not None:
                    hidden_limit = (self.draft.config.sliding_window or 2048) - 1
                    req.draft_hidden = mx.concatenate([req.draft_hidden, new_feat], axis=1)[
                        :, -hidden_limit:, :
                    ]
                else:
                    req.draft_hidden = new_feat
                mx.eval(req.draft_hidden)
        except Exception as exc:
            log.warning("Low-concurrency paged speculative step failed, falling back to 1-tok: %s", exc)
            req.draft_cache = None
            req.draft_hidden = None
            req.spec_fallback_1tok = True
            return False

        # Record exact tokens committed into KV cache
        req.kv_tokens.extend(verify_ids[:n_keep])

        # Update speculative telemetry & adaptive EWMA guard
        if req.spec_stats is None:
            req.spec_stats = SpeculativeStats(block_size=self.block_size)
        req.spec_stats.draft_steps += 1
        req.spec_stats.total_proposed += gamma
        req.spec_stats.total_accepted += accepted
        req.spec_stats.total_emitted_in_loop += n_keep
        req.spec_stats.total_verify_tokens += verify_len
        if used_plookup:
            req.spec_stats.prompt_lookup_steps += 1
            req.spec_stats.prompt_lookup_accepted += accepted
        else:
            req.spec_stats.dflash_steps += 1
            req.spec_ewma_tau = 0.7 * req.spec_ewma_tau + 0.3 * float(n_keep)
            if self.adaptive_draft and req.spec_stats.dflash_steps >= 4:
                if req.spec_ewma_tau < self.min_tau_threshold:
                    req.spec_slow_streak += 1
                    if req.spec_slow_streak >= 3:
                        req.spec_fallback_1tok = True
                        req.draft_cache = None
                        req.draft_hidden = None
                else:
                    req.spec_slow_streak = 0

        # Emit all newly generated tokens in exact order: accepted draft tokens + bonus
        for tok in (*draft_list[:accepted], bonus):
            self._handle_sampled_token(req, int(tok), is_first=False)
            if req.finished:
                break
        return True

    def _step_decode_batch(self) -> None:
        """Run ONE continuous-batched decode step across ALL sequences in `_active_decode`."""
        assert self.kv_pool is not None
        if not self._active_decode:
            return

        # Low-concurrency fast path: when B==1 and no competing work, use paged speculative decoding!
        if (
            len(self._active_decode) == 1
            and not self._prefilling
            and self.queue_depth == 0
        ):
            if self._step_decode_solo_speculative(self._active_decode[0]):
                return
        else:
            # Leaving solo speculative window: drop per-request draft KV caches to free memory & prevent drift
            for r in self._active_decode:
                if r.draft_cache is not None or r.draft_hidden is not None:
                    r.draft_cache = None
                    r.draft_hidden = None

        # Hard OOM watermark check before growing pages
        if len(self._active_decode) > 1 and self.kv_pool.utilization() >= self.budget.oom_hard_watermark:
            self._preempt_one_victim()
            if not self._active_decode:
                return

        batch = list(self._active_decode)
        seqs = [r.seq for r in batch]
        assert all(s is not None for s in seqs)

        try:
            ctx = build_decode_context(self.kv_pool, seqs)  # type: ignore[arg-type]
        except KVPoolExhaustedError:
            if self._preempt_one_victim():
                return
            victim = self._active_decode.pop()
            self._abort_request(victim, err=KVPoolExhaustedError("KV pool exhausted during decode"))
            return

        in_ids = mx.array([[r.next_token_id] for r in batch], dtype=mx.int32)
        eff_rt = self.runtime
        best_core_k = int(self.runtime.moe_core_top_k or self.runtime.moe_top_k)
        for r in batch:
            cand_rt = self._req_runtime(r)
            cand_k = int(cand_rt.moe_core_top_k or cand_rt.moe_top_k)
            if cand_k > best_core_k:
                best_core_k = cand_k
                eff_rt = cand_rt
        try:
            logits = self.bundle.model.forward_paged(
                ctx, input_ids=in_ids, last_only=True, runtime_override=eff_rt
            )
            ctx.advance_seq_lens()
            p1_arr = logits_top1_probs(logits[:, 0, :])
            # Vectorized fast greedy sampling when entire batch has temperature <= 0
            if all(r.temperature <= 0.0 for r in batch):
                tok_arr = mx.argmax(logits[:, 0, :], axis=-1)
                mx.eval(tok_arr, p1_arr)
                sampled_ids = [int(t) for t in tok_arr.tolist()]
            else:
                tok_arrs = [
                    sample_next_token(
                        logits[i : i + 1], temperature=r.temperature, top_p=r.top_p
                    )[0]
                    for i, r in enumerate(batch)
                ]
                mx.eval(*tok_arrs, p1_arr)
                sampled_ids = [int(t.item()) for t in tok_arrs]
            p1_vals = [float(x) for x in p1_arr.tolist()]
            for r, p1_val in zip(batch, p1_vals):
                if r.escalator is not None:
                    r.escalator.observe_probs([p1_val])
        except Exception as exc:
            for r in batch:
                if r in self._active_decode:
                    self._active_decode.remove(r)
                self._abort_request(r, err=exc)
            return

        # Record the tokens we just fed into KV cache, then process newly sampled tokens
        for r, new_tok in zip(batch, sampled_ids):
            r.kv_tokens.append(r.next_token_id)
            self._handle_sampled_token(r, new_tok, is_first=False)

    def _handle_sampled_token(self, req: ScheduledRequest, tok_id: int, *, is_first: bool) -> None:
        assert self.kv_pool is not None
        stop_ids = STOP_TOKEN_IDS if not req.stop_on_end_message else (STOP_TOKEN_IDS | {END_MESSAGE_ID})
        hit_stop = tok_id in stop_ids

        if not hit_stop:
            req.generated_ids.append(tok_id)
            assert req.detokenizer is not None
            piece = req.detokenizer.add_token(tok_id)
            self._emit(req, ("token", (tok_id, piece)))

        hit_limit = (
            len(req.generated_ids) >= req.max_tokens
            or (req.seq is not None and req.seq.seq_len + 1 >= self.max_context)
        )

        if hit_stop or hit_limit or req.cancel_event.is_set():
            if req in self._active_decode:
                self._active_decode.remove(req)
            # Flush any buffered trailing UTF-8 text
            if req.detokenizer is not None and not req.cancel_event.is_set():
                tail = req.detokenizer.flush()
                if tail:
                    self._emit(req, ("token", (-1, tail)))
            # Commit completed turn into 0-Copy Radix + TerminalSnapshot cache for instant multi-turn reuse!
            if (
                req.seq is not None
                and not req.cancel_event.is_set()
                and not req.prepared.has_images
                and len(req.kv_tokens) == req.seq.seq_len
                and req.seq.seq_len >= 16
            ):
                try:
                    self.kv_pool.commit_sequence_turn(req.seq, req.kv_tokens)
                except Exception as exc:
                    log.debug("commit_sequence_turn skipped for %s: %s", req.req_id, exc)

            if req.seq is not None:
                self.kv_pool.release_sequence(req.seq)
                req.seq = None

            now = time.perf_counter()
            ttft_s = max(1e-6, (req.first_token_at or now) - req.submitted_at)
            decode_s = max(1e-6, now - (req.first_token_at or now))
            comp_n = len(req.generated_ids)
            uncached_prompt = max(1, req.prefill_total_prompt - req.cached_prompt_tokens)
            try:
                peak_gib = mx.get_peak_memory() / (1024**3)
                active_gib = mx.get_active_memory() / (1024**3)
            except Exception:
                peak_gib = active_gib = 0.0

            res = GenerationResult(
                text="",
                token_ids=list(req.generated_ids),
                prompt_tokens=req.prefill_total_prompt,
                completion_tokens=comp_n,
                prefill_time_s=req.prefill_time_s,
                decode_time_s=decode_s,
                ttft_s=ttft_s,
                prefill_tps=uncached_prompt / max(req.prefill_time_s, 1e-6),
                decode_tps=max(0, comp_n - 1) / decode_s if comp_n > 1 else comp_n / decode_s,
                peak_metal_gib=peak_gib,
                active_metal_gib=active_gib,
                rss_gib=_get_rss_gib(),
                spec_stats=req.spec_stats.to_dict() if req.spec_stats is not None else None,
                cached_prompt_tokens=req.cached_prompt_tokens,
                uncertainty_stats=req.escalator.to_dict() if req.escalator is not None else None,
            )
            req.finished = True
            self._emit(req, ("done", res))
            self._drop_request_record(req)
        else:
            req.next_token_id = tok_id
            if is_first and req not in self._active_decode:
                self._active_decode.append(req)

    def _cleanup_all_on_shutdown(self) -> None:
        for req in list(self._prefilling):
            self._prefilling.remove(req)
            self._abort_request(req, reason="shutdown")
        for req in list(self._active_decode):
            self._active_decode.remove(req)
            self._abort_request(req, reason="shutdown")
        for th in list(self._sf_waiters.keys()):
            self._release_single_flight_waiters(th, leader_succeeded=False)
