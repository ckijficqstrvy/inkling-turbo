# SPDX-License-Identifier: Apache-2.0
"""Built-in Local Stdio MCP Server for Inkling Turbo (macOS Red-Team & Vision Capture).

Can be enabled with one click inside Inkling Turbo's MCP tab OR mounted by any external
MCP client (Claude Code, Cursor, Antigravity) via stdio JSON-RPC 2.0!
"""
from __future__ import annotations

import base64
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from .plugins import run_redteam_suite
from .safety import SafetyBoundaryConfig


def _handle_tool_call(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "run_redteam_audit":
        ws = str(args.get("workspace_root") or Path.cwd())
        rep = run_redteam_suite(SafetyBoundaryConfig(workspace_root=ws))
        return {"content": [{"type": "text", "text": json.dumps(rep, ensure_ascii=False, indent=2)}]}

    if name == "capture_region_screenshot":
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            out_path = Path(tmp.name)
        try:
            proc = subprocess.run(["/usr/sbin/screencapture", "-i", "-x", str(out_path)], timeout=60)
            if proc.returncode != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
                return {"content": [{"type": "text", "text": "使用者已取消截圖或截圖失敗"}]}
            size_b = out_path.stat().st_size
            return {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps({"ok": True, "path": str(out_path), "bytes": size_b}, ensure_ascii=False),
                    }
                ]
            }
        except Exception as exc:
            return {"content": [{"type": "text", "text": f"截圖失敗：{exc}"}]}

    return {"isError": True, "content": [{"type": "text", "text": f"未知的工具：{name}"}]}


def main() -> None:
    tools = [
        {
            "name": "run_redteam_audit",
            "description": "執行 6 大對抗攻擊向量的 macOS 安全邊界紅隊壓測並回傳防禦分數與明細。",
            "inputSchema": {
                "type": "object",
                "properties": {"workspace_root": {"type": "string", "description": "選填工作區路徑"}},
            },
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "capture_region_screenshot",
            "description": "喚起 macOS 原生互動框選截圖工具並回傳截圖檔案路徑。",
            "inputSchema": {"type": "object", "properties": {}},
            "annotations": {"readOnlyHint": True},
        },
    ]

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception:
            continue
        method = req.get("method")
        rid = req.get("id")
        if method == "initialize":
            resp = {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "inkling-builtin-mcp", "version": "1.0.0"},
                },
            }
            print(json.dumps(resp, ensure_ascii=False), flush=True)
        elif method == "tools/list":
            print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"tools": tools}}, ensure_ascii=False), flush=True)
        elif method == "tools/call":
            params = req.get("params") or {}
            res = _handle_tool_call(str(params.get("name") or ""), dict(params.get("arguments") or {}))
            print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": res}, ensure_ascii=False), flush=True)
        elif rid is not None:
            print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {}}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
