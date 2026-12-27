"""Tests for Route A difficulty-aware auto reasoning-effort router, gateway, and Agent escalation."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from inkling_turbo.dialect import (
    extract_request_thinking,
    normalize_config_effort,
    normalize_thinking_level,
)
from inkling_turbo.effort_router import StickyEffortCache, escalate_effort, route_reasoning_effort
from inkling_turbo.gateway import ControlDaemonState


def test_dialect_auto_aliases() -> None:
    assert normalize_thinking_level("auto") == "auto"
    assert normalize_thinking_level("adaptive") == "auto"
    assert normalize_config_effort("auto") == "auto"
    assert extract_request_thinking({"reasoning_effort": "auto"})[0] == "auto"
    assert extract_request_thinking({"thinking": {"type": "adaptive"}})[0] == "auto"


def test_router_tiers_overrides_extract_and_sticky() -> None:
    # Simple plain chat -> none
    eff, _ = route_reasoning_effort([{"role": "user", "content": "你好，今天過得怎樣？"}])
    assert eff == "none"

    eff_tr, _ = route_reasoning_effort([{"role": "user", "content": "請把這句翻成英文：今天天氣真好"}])
    assert eff_tr == "none"

    # Spatiotemporal prefix digits must NOT trigger math scoring
    eff_ts, _ = route_reasoning_effort(
        [{"role": "user", "content": "[目前時間：2026-12-26 23:10:00 +0800 | macOS]\n你好"}]
    )
    assert eff_ts == "none"

    # Long pure needle extraction stays fast (`none` in plain chat)
    long_doc = "系統效能觀測小組每週二定期檢查雲端叢集負載與快取命中率。\n" * 80
    eff_ext, _ = route_reasoning_effort(
        [{"role": "user", "content": f"請從以下長文中找出唯一授權通行碼，只回答該字串：\n\n{long_doc}"}]
    )
    assert eff_ext == "none"

    # Tool-mode floor is always >= low
    eff_tool, _ = route_reasoning_effort([{"role": "user", "content": "你好"}], has_tools=True)
    assert eff_tool == "low"
    eff_quick_tool, _ = route_reasoning_effort([{"role": "user", "content": "快速回答：現在幾點"}], mode="agent")
    assert eff_quick_tool == "low"

    # Explicit overrides
    eff_fast, _ = route_reasoning_effort([{"role": "user", "content": "快速回答：實作快速排序並分析複雜度"}])
    assert eff_fast == "none"
    eff_deep, _ = route_reasoning_effort([{"role": "user", "content": "請仔細思考：這題怎麼解？"}])
    assert eff_deep == "high"

    # Code & math/logic escalate to medium / high
    eff_code, _ = route_reasoning_effort(
        [{"role": "user", "content": "實作 Python 函式處理 LRU Cache，必須處理容量 0 與 O(1) 時間複雜度\n```python\nclass LRU:\n    pass\n```"}]
    )
    assert eff_code in ("medium", "high")

    eff_math, _ = route_reasoning_effort(
        [{"role": "user", "content": "請嚴格證明 12 顆球裡有一顆重量不同，用天平最少稱幾次找出它？"}]
    )
    assert eff_math == "high"

    # English coding signature & Chinese combinatorics / ordering puzzles route >= low
    eff_en_py, _ = route_reasoning_effort(
        [{"role": "user", "content": "Write a Python function `solve(nums: list[int]) -> int` returning the max sum."}]
    )
    assert eff_en_py in ("low", "medium")
    eff_comb, _ = route_reasoning_effort(
        [{"role": "user", "content": "5 名男生和 3 名女生排成一列，互不相鄰，共有幾種排法？"}]
    )
    assert eff_comb in ("low", "medium")
    eff_rank, _ = route_reasoning_effort(
        [{"role": "user", "content": "甲、乙、丙、丁四人比賽，乙比丙快，甲不是第一，請問名次？"}]
    )
    assert eff_rank in ("low", "medium")

    # Monotonic sticky floor preserves Prefix KV Cache
    eff_sticky, reason_sticky = route_reasoning_effort(
        [{"role": "user", "content": "謝謝！"}],
        sticky_effort="medium",
    )
    assert eff_sticky == "medium" and "sticky" in reason_sticky

    eff_upgrade, _ = route_reasoning_effort(
        [{"role": "user", "content": "請深入思考並完整推導這個定理"}],
        sticky_effort="low",
    )
    assert eff_upgrade == "high"

    # Failure escalation helper
    assert escalate_effort("none") == "low"
    assert escalate_effort("low") == "medium"
    assert escalate_effort("medium") == "high"
    assert escalate_effort("high") == "high"
    eff_fail2, _ = route_reasoning_effort([{"role": "user", "content": "hi"}], has_tools=True, failure_count=2)
    assert eff_fail2 == "medium"
    eff_fail4, _ = route_reasoning_effort([{"role": "user", "content": "hi"}], has_tools=True, failure_count=4)
    assert eff_fail4 == "high"


def test_gateway_and_agent_auto_routing_and_escalation(tmp_path: Path) -> None:
    seen_efforts: list[str] = []
    call_idx = {"n": 0}

    class MockEngineHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_efforts.append(str(body.get("reasoning_effort")))
            call_idx["n"] += 1
            n = call_idx["n"]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.end_headers()
            # Calls 1..2 emit failing tool calls to trigger automatic escalation in Agent loop
            if n in (1, 2):
                # First call targets missing file #1, second targets missing file #2 (avoid StallWatchdog)
                chunk = {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": f"call_{n}",
                                        "type": "function",
                                        "function": {
                                            "name": "read_file",
                                            "arguments": json.dumps({"path": f"missing_{n}.txt"}),
                                        },
                                    }
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                }
            else:
                chunk = {"choices": [{"delta": {"content": "完成。"}, "finish_reason": "stop"}]}
            self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockEngineHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    ctrl = ControlDaemonState(root_dir=tmp_path, control_port=0)
    ctrl.save_config(
        {
            "gateway_port": port,
            "bind_host": "127.0.0.1",
            "gateway_enabled": False,
            "default_reasoning_effort": "auto",
            "force_reasoning_effort": False,
        }
    )
    ctrl.agent._ensure_engine_ready = lambda timeout_s=120.0: (True, "ready")

    try:
        # 1. Agent run starts at `low` (simple prompt + tool floor), fails read_file twice -> escalates to `medium`
        run = ctrl.agent.start_run(prompt="看一下工作區", session_id="auto-s1", mode="agent", reasoning_effort="default")
        assert run["ok"] is True
        q = ctrl.agent.get_event_queue(run["run_id"])
        assert q is not None
        events: list[dict[str, Any]] = []
        while True:
            ev = q.get(timeout=10.0)
            if ev is None:
                break
            events.append(ev)

        routed = [e for e in events if e.get("type") == "effort_routed"]
        assert len(routed) == 2
        assert routed[0]["effort"] == "low" and routed[0]["escalated"] is False
        assert routed[1]["effort"] == "medium" and routed[1]["escalated"] is True
        assert routed[1]["from_effort"] == "low"
        assert seen_efforts[:3] == ["low", "low", "medium"]

        # Persisted assistant message retains routed effort metadata for history view
        saved_s1 = ctrl.agent.load_session_messages("auto-s1")
        asst_s1 = [m for m in saved_s1 if m.get("role") == "assistant"][-1]
        assert asst_s1["routed_effort"] == "medium"
        assert asst_s1["routed_from_effort"] == "low"
        assert asst_s1["routed_escalated"] is True
        assert asst_s1["routed_reason"]

        # 2. Next turn in same session stays sticky at `medium` (no downgrade -> KV cache kept)
        run2 = ctrl.agent.start_run(prompt="謝謝", session_id="auto-s1", mode="agent", reasoning_effort="default")
        q2 = ctrl.agent.get_event_queue(run2["run_id"])
        assert q2 is not None
        ev2: list[dict[str, Any]] = []
        while True:
            ev = q2.get(timeout=10.0)
            if ev is None:
                break
            ev2.append(ev)
        r2 = [e for e in ev2 if e.get("type") == "effort_routed"]
        assert len(r2) == 1 and r2[0]["effort"] == "medium" and "sticky" in r2[0]["reason"]

        # 3. Simulate daemon restart (in-memory dict cleared) -> sticky hydrates from JSONL history!
        ctrl.agent._session_auto_effort.clear()
        run_restart = ctrl.agent.start_run(prompt="謝謝", session_id="auto-s1", mode="agent", reasoning_effort="default")
        qr = ctrl.agent.get_event_queue(run_restart["run_id"])
        assert qr is not None
        evr: list[dict[str, Any]] = []
        while True:
            ev = qr.get(timeout=10.0)
            if ev is None:
                break
            evr.append(ev)
        rr = [e for e in evr if e.get("type") == "effort_routed"]
        assert len(rr) == 1 and rr[0]["effort"] == "medium" and "sticky" in rr[0]["reason"]

        # 4. Deleting session clears sticky floor
        ctrl.agent.delete_session("auto-s1")
        assert "auto-s1" not in ctrl.agent._session_auto_effort

        # 5. Plain chat resolves simple prompt to `none`
        run3 = ctrl.agent.start_run(prompt="你好", session_id="auto-plain", mode="plain", reasoning_effort="default")
        q3 = ctrl.agent.get_event_queue(run3["run_id"])
        assert q3 is not None
        ev3: list[dict[str, Any]] = []
        while True:
            ev = q3.get(timeout=10.0)
            if ev is None:
                break
            ev3.append(ev)
        r3 = [e for e in ev3 if e.get("type") == "effort_routed"]
        assert len(r3) == 1 and r3[0]["effort"] == "none"

        assert ctrl.get_config()["default_reasoning_effort"] == "auto"
    finally:
        srv.shutdown()
        srv.server_close()
        ctrl.agent.mcp.close_all()
        ctrl.pool.close_all()


def test_sticky_effort_cache_isolation_monotonic_and_lru() -> None:
    cache = StickyEffortCache(max_entries=16)
    u1 = [{"role": "user", "content": "請嚴格證明 12 顆球最少稱幾次"}]
    # Turn 1 never hits sticky
    assert cache.get_for_turn(u1, has_tools=False) is None

    cache.record_turn(u1, "答案是 3 次。", has_tools=False, effort="high")

    # Turn 2 of the exact same conversation hits sticky = high
    turn2 = u1 + [{"role": "assistant", "content": "答案是 3 次。"}, {"role": "user", "content": "謝謝"}]
    assert cache.get_for_turn(turn2, has_tools=False) == "high"

    # Brand-new unrelated chat saying "謝謝" or same u1 must NOT collide
    assert cache.get_for_turn([{"role": "user", "content": "謝謝"}], has_tools=False) is None
    assert cache.get_for_turn(u1, has_tools=False) is None
    # Different has_tools namespace stays isolated
    assert cache.get_for_turn(turn2, has_tools=True) is None

    # Recording a lower effort for the exact same history never downgrades
    cache.record_turn(u1, "答案是 3 次。", has_tools=False, effort="low")
    assert cache.get_for_turn(turn2, has_tools=False) == "high"

    # Bounded LRU eviction keeps size <= max_entries
    for i in range(25):
        m = [{"role": "user", "content": f"q-{i}"}]
        cache.record_turn(m, f"a-{i}", has_tools=False, effort="low")
    assert len(cache._data) == 16


def test_router_simplified_chinese_triggers_and_agent_language(monkeypatch) -> None:
    from inkling_turbo.agent.runtime import build_agent_system_prompt, build_plain_system_prompt

    eff_sc_simple, _ = route_reasoning_effort([{"role": "user", "content": "请把这句话翻译成英文：今天天气很好"}])
    assert eff_sc_simple == "none"

    eff_sc_code, _ = route_reasoning_effort(
        [{"role": "user", "content": "实现一个拓扑排序算法，分析时间复杂度与空间复杂度，必须包含单元测试"}]
    )
    assert eff_sc_code in ("low", "medium", "high")

    eff_sc_code_fenced, _ = route_reasoning_effort(
        [{"role": "user", "content": "实现 Python 函数处理 LRU 缓存，必须支持容量 0 与 O(1) 时间复杂度\n```python\nclass LRU:\n    pass\n```"}]
    )
    assert eff_sc_code_fenced in ("medium", "high")

    eff_sc_math, _ = route_reasoning_effort(
        [{"role": "user", "content": "请严格证明 12 个球里有一个重量不同，用天平最少称几次找出来？"}]
    )
    assert eff_sc_math == "high"

    eff_sc_quick, _ = route_reasoning_effort([{"role": "user", "content": "简短回答：实现快速排序算法"}])
    assert eff_sc_quick == "none"

    # Agent system prompt defaults to `auto` (follows user language) and supports explicit modes
    monkeypatch.delenv("INKLING_AGENT_LANGUAGE", raising=False)
    assert "same language as the user" in build_agent_system_prompt()
    assert "same language as the user" in build_plain_system_prompt()
    monkeypatch.setenv("INKLING_AGENT_LANGUAGE", "zh-TW")
    assert "台灣繁體中文" in build_agent_system_prompt()
    monkeypatch.setenv("INKLING_AGENT_LANGUAGE", "zh-CN")
    assert "简体中文" in build_agent_system_prompt()
    monkeypatch.setenv("INKLING_AGENT_LANGUAGE", "en")
    assert "English" in build_agent_system_prompt()
