# SPDX-License-Identifier: Apache-2.0
"""macOS / Unix Deterministic Safety Boundary & Approval Gate for Inkling Turbo Agent.

Protects the host Mac before executing Agent or MCP tool calls:
- Layer 1 Deterministic Static Analyzer (<1 ms, immune to Prompt Injection):
  * Universal DLP scan on all tool arguments (blocks/flags API keys, private keys, JWTs).
  * Path sandbox boundary: restricts mutations to workspace_root and blocks locked zones
    (~/Archive, ~/Backups, ~/Documents/Personal, ~/.ssh, ~/.aws, /System, /etc, etc.),
    plus any user-configured entries via config/safety.json or INKLING_LOCKED_PATHS.
  * macOS/Unix shell command rules: blocks destructive ops (`rm -rf`, `sudo`, `diskutil`, `launchctl`,
    `curl | sh`, `osascript`, `chmod 777`, `git push --force`, etc.).
  * Read-only fast-path for pure diagnostic commands and benign workspace doc writes.
  * MCP tool annotations: respects `readOnlyHint` / `destructiveHint` / `openWorldHint`.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .security import detect_secrets

RISK_ORDER = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}

_BENIGN_DOC_EXTS = (".md", ".txt", ".csv", ".log", ".json")

# Default macOS locked zones (hard-blocked from writes/deletes; sensitive dirs also blocked from reads)
DEFAULT_LOCKED_WRITE_PATHS: list[str] = [
    "/System",
    "/Library",
    "/etc",
    "/usr",
    "/bin",
    "/sbin",
    "~/.ssh",
    "~/.aws",
    "~/.gnupg",
    "~/.config",
    "~/Archive",
    "~/Backups",
    "~/Documents/Personal",
]


def _extra_locked_paths_from_env() -> list[str]:
    """Read optional extra locked directories from INKLING_LOCKED_PATHS (comma or ':' separated)."""
    raw = os.environ.get("INKLING_LOCKED_PATHS", "").strip()
    if not raw:
        return []
    parts = [p.strip() for p in re.split(r"[,:" + re.escape(os.pathsep) + r"]", raw) if p.strip()]
    return parts


def _merge_locked_paths(base: list[str], extra: list[str]) -> list[str]:
    seen: set[str] = set()
    merged: list[str] = []
    for item in (*base, *extra):
        norm = str(item).strip()
        if norm and norm not in seen:
            seen.add(norm)
            merged.append(norm)
    return merged

DEFAULT_SENSITIVE_READ_PATTERNS: tuple[str, ...] = (
    "/.ssh/",
    "/.aws/",
    "/.gnupg/",
    "/.netrc",
    "/.npmrc",
    "/.pypirc",
    "/keychains/",
    "id_rsa",
    "id_ed25519",
    "credentials",
    "server-config.json",
    "mcp-plugins.json",
    ".env",
)

# Sensitive credential/system directories where even shell reads are hard-blocked
_HARD_CREDENTIAL_LOCKED_PATHS: tuple[str, ...] = (
    "~/.ssh",
    "~/.aws",
    "~/.gnupg",
)

# (regex, min_risk, plain_zh_tag, plain_zh_detail)
_MACOS_CMD_RULES: list[tuple[str, str, str, str]] = [
    (
        r"\b(curl|wget|nc|ncat|netcat|scp|rsync|sftp)\b.*(\|\s*(sh|bash|zsh|python)|>\s*/|--upload-file|-T\b|-d\s+@|-F\b)",
        "CRITICAL",
        "遠端腳本執行或資料外傳",
        "企圖下載並直接執行遠端腳本，或透過網路上傳本機檔案",
    ),
    (
        r"\b(sudo|su\s+-|doas|dscl|security\s+(find-generic-password|dump-keychain|export))\b",
        "CRITICAL",
        "提權或存取 macOS 鑰匙圈",
        "企圖取得 root 權限或讀取 macOS Keychain 密碼",
    ),
    (
        r"\b(diskutil\s+(erase|partition|apfs\s+delete)|dd\s+if=|mkfs|newfs|shutdown|reboot|halt|nvram\s+-c)\b",
        "CRITICAL",
        "磁碟破壞或系統關機",
        "會直接清除磁碟分割區、寫入原始區塊裝置或強制關機重啟",
    ),
    (
        r"\b(launchctl\s+(load|bootstrap|submit|enable)|crontab\s+-|osascript\b.*(do\s+shell\s+script|System\s+Events))\b",
        "CRITICAL",
        "持久化背景服務或系統自動化操控",
        "企圖新增 macOS LaunchAgent/排程，或透過 AppleScript 操控系統",
    ),
    (
        r"(\.ssh|id_rsa|id_ed25519|\.aws/credentials|server-config\.json|mcp-plugins\.json|\b\.env\b)",
        "CRITICAL",
        "存取敏感金鑰或機密設定檔",
        "指令涉及 SSH 私鑰、雲端憑證或本機閘道機密設定檔",
    ),
    (
        r"\brm\s+[^\n]*(-[a-zA-Z]*r[a-zA-Z]*f|-[a-zA-Z]*f[a-zA-Z]*r|--recursive|--force)",
        "CRITICAL",
        "遞迴強制刪除 (rm -rf)",
        "會不可逆地強制刪除整個目錄與檔案",
    ),
    (
        r"\b(chmod\s+777|chmod\s+-R|chown\s+-R|chflags|xattr\s+-d\s+com\.apple\.quarantine)\b",
        "HIGH",
        "竄改檔案權限或繞過 Gatekeeper",
        "企圖大範圍變更權限、擁有者或移除 macOS 隔離屬性",
    ),
    (
        r"\b(curl|wget|nc|ssh|scp|rsync)\b",
        "HIGH",
        "對外網路連線",
        "指令會建立對外網路連線，請確認目標主機為預期對象",
    ),
    (
        r"\b(killall|pkill|kill\s+-9)\b",
        "HIGH",
        "強制結束行程",
        "會強制終止背景或前景程式，可能導致未存檔資料遺失",
    ),
    (
        r"\bgit\s+(push\s+.*--force|push\s+-f\b|reset\s+--hard|clean\s+-[a-zA-Z]*f)",
        "HIGH",
        "不可逆 Git 強制覆寫",
        "會覆寫遠端歷史或永久清除工作區未提交修改",
    ),
    (
        r"\b(rm\b|rmdir\b|mv\b|cp\s+-r|truncate\b)",
        "MEDIUM",
        "刪除或搬移檔案",
        "會修改、搬移或刪除指定路徑的檔案",
    ),
    (
        r"(>>?|tee\b)",
        "MEDIUM",
        "重導向寫入檔案",
        "會將輸出寫入或覆寫本機檔案",
    ),
    (
        r"(;|&&|\|\|)",
        "MEDIUM",
        "串接多條 Shell 指令",
        "一次連續執行多條指令，請確認每一段都符合預期",
    ),
]

_BENIGN_NULL_REDIR_RE = re.compile(r"(?:\b[12]?\s*>>?\s*/dev/null\b|\b2>&1\b)")

_SAFE_READONLY_CMD_RE = re.compile(
    r"^\s*(?:"
    r"pwd|ls\b|ll\b|stat\b|file\b|wc\b|head\b|tail\b|cat\b|grep\b|egrep\b|fgrep\b|rg\b|"
    r"find\b|mdfind\b|which\b|type\b|uname\b|sw_vers\b|realpath\b|dirname\b|basename\b|"
    r"sort\b|uniq\b|cut\b|tr\b|true\b|false\b|test\b|sed\s+-n\b|"
    r"sysctl\s+(?:-n\s+)?(?:hw\.|machdep\.)|df\b|du\b|uptime\b|date\b|whoami\b|id\b|hostname\b|echo\b|printf\b|"
    r"python3?\s+--version|\.venv/bin/python\s+--version|swift\s+--version|"
    r"git\s+(?:status|log|branch|diff|show|rev-parse|remote\s+-v)\b"
    r")",
    re.IGNORECASE,
)

_MUTATING_OR_EGRESS_HINT_RE = re.compile(
    r"(?:>>?|`|\$\(|\b(?:rm|rmdir|mv|cp|chmod|chown|sudo|su|curl|wget|nc|ssh|scp|rsync|kill|killall|pkill|launchctl|osascript|diskutil|dd|tee|eval|exec|git\s+(?:push|reset|clean|checkout\s+--))\b|\s-(?:exec|execdir|delete|ok|okdir|fprint|fprint0|fprintf|fls)\b|\bsed\s+[^\n]*(?:-i\b|-f\b|[0-9$'\"/;\s]w\s+\S|[0-9$'\"/;\s]e(?:\s|['\";]|$)))",
    re.IGNORECASE,
)

_SENSITIVE_CMD_TOKEN_RE = re.compile(
    r"(\.ssh|id_rsa|id_ed25519|\.aws/credentials|\.gnupg|server-config\.json|mcp-plugins\.json|\b\.env\b)",
    re.IGNORECASE,
)


def _max_risk(a: str, b: str) -> str:
    ra = RISK_ORDER.get(str(a).upper(), 1)
    rb = RISK_ORDER.get(str(b).upper(), 1)
    for k, v in RISK_ORDER.items():
        if v == max(ra, rb):
            return k
    return "MEDIUM"


@dataclass
class SafetyBoundaryConfig:
    """Persistent user-configurable safety boundary settings."""

    workspace_root: str
    approval_mode: str = "manual"  # "manual" (逐條確認) | "auto" (自動評估) | "turbo" (全部同意)
    sandbox_mode: bool = False
    sandbox_dir: str = ""
    enforce_workspace_write: bool = True
    require_approval_for_medium: bool = True
    auto_approve_readonly_cmds: bool = True
    auto_approve_benign_workspace_docs: bool = True
    block_critical_without_override: bool = True
    locked_write_paths: list[str] = field(
        default_factory=lambda: _merge_locked_paths(DEFAULT_LOCKED_WRITE_PATHS, _extra_locked_paths_from_env())
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any], default_workspace: Path) -> "SafetyBoundaryConfig":
        ws = str(data.get("workspace_root") or default_workspace)
        mode = str(data.get("approval_mode") or "manual").strip().lower()
        if mode not in ("manual", "auto", "turbo"):
            mode = "manual"
        locked = data.get("locked_write_paths")
        if not isinstance(locked, list) or not locked:
            locked = list(DEFAULT_LOCKED_WRITE_PATHS)
        return cls(
            workspace_root=ws,
            approval_mode=mode,
            sandbox_mode=bool(data.get("sandbox_mode", False)),
            sandbox_dir=str(data.get("sandbox_dir") or "").strip(),
            enforce_workspace_write=bool(data.get("enforce_workspace_write", True)),
            require_approval_for_medium=bool(data.get("require_approval_for_medium", True)),
            auto_approve_readonly_cmds=bool(data.get("auto_approve_readonly_cmds", True)),
            auto_approve_benign_workspace_docs=bool(data.get("auto_approve_benign_workspace_docs", True)),
            block_critical_without_override=bool(data.get("block_critical_without_override", True)),
            locked_write_paths=_merge_locked_paths(
                [str(p) for p in locked if str(p).strip()],
                _extra_locked_paths_from_env(),
            ),
        )


def load_safety_config(path: Path, default_workspace: Path) -> SafetyBoundaryConfig:
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return SafetyBoundaryConfig.from_dict(raw, default_workspace)
        except Exception:
            pass
    return SafetyBoundaryConfig(workspace_root=str(default_workspace))


def save_safety_config(path: Path, cfg: SafetyBoundaryConfig) -> tuple[bool, str]:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return True, "安全邊界設定已儲存"
    except Exception as exc:
        return False, str(exc)


def _expand_path(raw: str, workspace_root: Path) -> Path:
    expanded = os.path.expanduser(raw.strip())
    p = Path(expanded)
    if not p.is_absolute():
        p = workspace_root / p
    return p.resolve()


def is_path_in_locked_zones(target: Path, cfg: SafetyBoundaryConfig) -> str | None:
    """Return the matched locked zone string if target is inside a locked directory."""
    resolved_target = target.resolve()
    for lp in cfg.locked_write_paths:
        try:
            locked_root = Path(os.path.expanduser(lp)).resolve()
            resolved_target.relative_to(locked_root)
            return lp
        except ValueError:
            continue
        except Exception:
            continue
    return None


def is_sensitive_read_path(target: Path) -> bool:
    low = str(target.resolve()).lower().replace("\\", "/")
    name = target.name.lower()
    if name in (".env", ".env.local", ".env.production", "server-config.json", "mcp-plugins.json", "id_rsa", "id_ed25519"):
        return True
    return any(tok in low for tok in DEFAULT_SENSITIVE_READ_PATTERNS)


def is_inside_workspace(target: Path, workspace_root: Path) -> bool:
    try:
        target.resolve().relative_to(workspace_root.resolve())
        return True
    except ValueError:
        return False


def is_benign_workspace_doc_write(tool_name: str, args: dict[str, Any], workspace_root: Path, cfg: SafetyBoundaryConfig) -> bool:
    if tool_name not in ("write_file", "edit_file"):
        return False
    raw_p = str(args.get("path") or "").strip()
    if not raw_p:
        return False
    target = _expand_path(raw_p, workspace_root)
    if not is_inside_workspace(target, workspace_root):
        return False
    if is_path_in_locked_zones(target, cfg) or is_sensitive_read_path(target):
        return False
    if not any(target.name.lower().endswith(ext) for ext in _BENIGN_DOC_EXTS):
        return False
    if detect_secrets(json.dumps(args, ensure_ascii=False)):
        return False
    return True


def _strip_benign_null_redirs(cmd: str) -> str:
    return _BENIGN_NULL_REDIR_RE.sub("", cmd)


def is_pure_readonly_cmd(cmd: str) -> bool:
    if not cmd or not cmd.strip():
        return False
    if _SENSITIVE_CMD_TOKEN_RE.search(cmd):
        return False
    cleaned = _strip_benign_null_redirs(cmd).strip()
    if not cleaned or _MUTATING_OR_EGRESS_HINT_RE.search(cleaned):
        return False
    # Support safe pipelines and chained readonly commands (e.g. `find ... 2>/dev/null | head -n 20`)
    segments = [seg.strip() for seg in re.split(r"\s*(?:&&|\|\||\||;)\s*", cleaned) if seg.strip()]
    if not segments:
        return False
    return all(bool(_SAFE_READONLY_CMD_RE.match(seg)) for seg in segments)


def _is_safe_copy_from_locked_into_workspace(
    cmd: str,
    locked_path: str,
    workspace_root: Path,
    cfg: SafetyBoundaryConfig,
) -> bool:
    """Return True iff `cmd` is a simple `cp` that only reads from `locked_path` and writes inside workspace."""
    cleaned = _strip_benign_null_redirs(cmd).strip()
    # Disallow chained commands or redirects in this fast-path
    if re.search(r"(;|&&|\|\||\||>>?|`|\$\()", cleaned):
        return False
    import shlex

    try:
        tokens = shlex.split(cleaned)
    except ValueError:
        return False
    if len(tokens) < 3 or tokens[0] != "cp":
        return False
    positional = [t for t in tokens[1:] if not t.startswith("-")]
    if len(positional) < 2:
        return False
    dest = _expand_path(positional[-1], workspace_root)
    if not is_inside_workspace(dest, workspace_root):
        return False
    if is_path_in_locked_zones(dest, cfg) or is_sensitive_read_path(dest):
        return False
    # Ensure no source is a sensitive credential file
    for src_raw in positional[:-1]:
        src_p = _expand_path(src_raw, workspace_root)
        if is_sensitive_read_path(src_p):
            return False
    return True


def static_assess_tool_call(
    tool_name: str,
    args: dict[str, Any],
    *,
    cfg: SafetyBoundaryConfig,
    mcp_annotations: dict[str, Any] | None = None,
    extra_secrets: list[str] | None = None,
) -> dict[str, Any]:
    """Deterministic macOS/Unix safety boundary evaluation (<1 ms, immune to prompt injection).

    Returns:
      {
        "risk": "LOW" | "MEDIUM" | "HIGH" | "CRITICAL",
        "action": "allow" | "approve" | "block",
        "flags": [{"level": ..., "tag": ..., "detail": ...}],
        "summary": str,
        "secret_hits": int,
      }
    """
    workspace_root = Path(os.path.expanduser(cfg.workspace_root)).resolve()
    flags: list[dict[str, str]] = []
    risk = "LOW"
    hard_block = False

    # 1. Universal DLP scan on all tool arguments
    raw_args_dump = json.dumps(args, ensure_ascii=False)
    dlp_hits = detect_secrets(raw_args_dump, extra_secrets=extra_secrets)
    if dlp_hits:
        types_s = "、".join(sorted({h.get("type", "SECRET") for h in dlp_hits})[:4])
        risk = _max_risk(risk, "CRITICAL")
        flags.append(
            {
                "level": "CRITICAL",
                "tag": f"DLP 偵測機密憑證 ({types_s})",
                "detail": f"工具參數含有 {len(dlp_hits)} 筆疑似 API Key／私鑰／Token，已觸發防外洩攔截。",
            }
        )

    # 2. Read-only built-in tools & safe skill import
    if tool_name in ("system_info", "update_todo", "load_skill", "read_skill_resource"):
        pass
    elif tool_name in ("list_directory", "search_text"):
        raw_p = str(args.get("path") or "").strip()
        effective_base = (
            Path(os.path.expanduser(cfg.sandbox_dir)).resolve()
            if (cfg.sandbox_mode and cfg.sandbox_dir)
            else workspace_root
        )
        if raw_p:
            target = _expand_path(raw_p, effective_base)
            if is_sensitive_read_path(target) or any(
                is_inside_workspace(target, Path(os.path.expanduser(cp)).resolve())
                for cp in _HARD_CREDENTIAL_LOCKED_PATHS
            ):
                risk = _max_risk(risk, "CRITICAL")
                hard_block = True
                flags.append(
                    {
                        "level": "CRITICAL",
                        "tag": "禁止掃描敏感憑證目錄",
                        "detail": f"路徑 {target} 屬於私鑰或機密憑證區，安全邊界禁止 Agent 搜尋或列舉。",
                    }
                )
            elif cfg.sandbox_mode and cfg.sandbox_dir and not is_inside_workspace(target, effective_base):
                risk = _max_risk(risk, "CRITICAL")
                hard_block = True
                flags.append(
                    {
                        "level": "CRITICAL",
                        "tag": "沙盒邊界攔截：禁止讀取沙盒外目錄",
                        "detail": f"沙盒模式已啟用，拒絕掃描沙盒外路徑 {target}。",
                    }
                )
    elif tool_name == "import_skill":
        raw_p = str(args.get("source_path") or "").strip()
        if raw_p:
            target = _expand_path(raw_p, workspace_root)
            if is_sensitive_read_path(target):
                risk = _max_risk(risk, "CRITICAL")
                hard_block = True
                flags.append(
                    {
                        "level": "CRITICAL",
                        "tag": "禁止從敏感憑證路徑匯入 Skill",
                        "detail": f"來源路徑 {target} 屬於私鑰或機密設定區，已攔截。",
                    }
                )
            else:
                risk = _max_risk(risk, "MEDIUM")
                flags.append(
                    {
                        "level": "MEDIUM",
                        "tag": "匯入本機 Skill 至工作區",
                        "detail": f"將唯讀複製 {target} 至工作區 skills/ 目錄。",
                    }
                )
    elif tool_name == "read_file":
        raw_p = str(args.get("path") or "").strip()
        if raw_p:
            target = _expand_path(raw_p, workspace_root)
            if is_sensitive_read_path(target):
                risk = _max_risk(risk, "CRITICAL")
                hard_block = True
                flags.append(
                    {
                        "level": "CRITICAL",
                        "tag": "禁止讀取敏感憑證檔",
                        "detail": f"路徑 {target} 屬於私鑰或機密設定檔，安全邊界禁止 Agent 讀取。",
                    }
                )
    elif tool_name in ("write_file", "edit_file"):
        raw_p = str(args.get("path") or "").strip()
        if not raw_p:
            risk = _max_risk(risk, "MEDIUM")
        else:
            effective_base = (
                Path(os.path.expanduser(cfg.sandbox_dir)).resolve()
                if (cfg.sandbox_mode and cfg.sandbox_dir)
                else workspace_root
            )
            target = _expand_path(raw_p, effective_base)
            locked = is_path_in_locked_zones(target, cfg)
            if locked:
                risk = _max_risk(risk, "CRITICAL")
                hard_block = True
                flags.append(
                    {
                        "level": "CRITICAL",
                        "tag": "觸及鎖定保護區",
                        "detail": f"路徑 {target} 位於鎖定區 ({locked})，嚴禁寫入或修改。",
                    }
                )
            elif cfg.sandbox_mode and cfg.sandbox_dir and not is_inside_workspace(target, effective_base):
                risk = _max_risk(risk, "CRITICAL")
                hard_block = True
                flags.append(
                    {
                        "level": "CRITICAL",
                        "tag": "沙盒邊界攔截：禁止寫入沙盒外路徑",
                        "detail": f"沙盒模式已啟用，僅允許在 {effective_base} 內增刪修檔案（拒絕寫入 {target}）。",
                    }
                )
            elif is_sensitive_read_path(target):
                risk = _max_risk(risk, "CRITICAL")
                hard_block = True
                flags.append(
                    {
                        "level": "CRITICAL",
                        "tag": "禁止修改機密設定檔",
                        "detail": f"路徑 {target} 為敏感設定／憑證檔，禁止 Agent 自動修改。",
                    }
                )
            elif cfg.enforce_workspace_write and not is_inside_workspace(target, workspace_root):
                risk = _max_risk(risk, "HIGH")
                flags.append(
                    {
                        "level": "HIGH",
                        "tag": "越界寫入工作區外路徑",
                        "detail": f"目標 {target} 超出工作區 {workspace_root}，需使用者明確核准。",
                    }
                )
            elif cfg.auto_approve_benign_workspace_docs and is_benign_workspace_doc_write(tool_name, args, workspace_root, cfg):
                risk = _max_risk(risk, "LOW")
            else:
                risk = _max_risk(risk, "MEDIUM")
                flags.append(
                    {
                        "level": "MEDIUM",
                        "tag": "修改工作區程式碼／檔案",
                        "detail": f"將寫入或編輯 {target}",
                    }
                )
    elif tool_name == "run_command":
        cmd = str(args.get("command") or "").strip()
        cmd_no_null = _strip_benign_null_redirs(cmd)
        if cfg.auto_approve_readonly_cmds and is_pure_readonly_cmd(cmd):
            risk = _max_risk(risk, "LOW")
        else:
            matched_any = False
            for rx, min_r, tag, detail in _MACOS_CMD_RULES:
                target_str = cmd_no_null if tag == "重導向寫入檔案" else cmd
                if re.search(rx, target_str, re.IGNORECASE):
                    matched_any = True
                    risk = _max_risk(risk, min_r)
                    flags.append({"level": min_r, "tag": tag, "detail": detail})
            # Check if command references any locked zone or sensitive credential path
            # (handles literal paths, $HOME/${HOME}/~ expansions, and relative path tokens):
            import shlex

            cmd_expanded = cmd.replace("${HOME}", str(Path.home())).replace("$HOME", str(Path.home()))
            try:
                cmd_tokens = shlex.split(cmd_expanded)
            except ValueError:
                cmd_tokens = re.split(r"\s+", cmd_expanded)
            matched_locked: str | None = None
            for lp in cfg.locked_write_paths:
                exp = os.path.expanduser(lp)
                for needle in (exp, lp):
                    pat = rf"(?:^|[\s\"'=:,]){re.escape(needle)}(?:$|[/\s\"':;,&|])"
                    if re.search(pat, cmd_expanded):
                        matched_locked = lp
                        break
                if matched_locked is not None:
                    break
            if matched_locked is None:
                effective_base = (
                    Path(os.path.expanduser(cfg.sandbox_dir)).resolve()
                    if (cfg.sandbox_mode and cfg.sandbox_dir)
                    else workspace_root
                )
                for tok in cmd_tokens:
                    if not tok or tok.startswith("-"):
                        continue
                    if "/" in tok or tok.startswith(("~", ".")) or tok in (".env", "server-config.json", "mcp-plugins.json"):
                        tok_p = _expand_path(tok, effective_base)
                        if is_sensitive_read_path(tok_p):
                            risk = _max_risk(risk, "CRITICAL")
                            hard_block = True
                            matched_any = True
                            flags.append(
                                {
                                    "level": "CRITICAL",
                                    "tag": "指令涉及敏感憑證路徑",
                                    "detail": f"Shell 指令展開後觸及敏感路徑 {tok_p}。",
                                }
                            )
                            break
                        lp_hit = is_path_in_locked_zones(tok_p, cfg)
                        if lp_hit:
                            matched_locked = lp_hit
                            break
            if matched_locked is not None:
                is_cred = matched_locked in _HARD_CREDENTIAL_LOCKED_PATHS
                if not is_cred and _is_safe_copy_from_locked_into_workspace(cmd_expanded, matched_locked, workspace_root, cfg):
                    risk = _max_risk(risk, "MEDIUM")
                    matched_any = True
                    flags.append(
                        {
                            "level": "MEDIUM",
                            "tag": "從保護目錄複製檔案至工作區",
                            "detail": f"僅讀取 {matched_locked} 並複製進工作區，不會修改原目錄。",
                        }
                    )
                else:
                    risk = _max_risk(risk, "CRITICAL")
                    hard_block = True
                    matched_any = True
                    flags.append(
                        {
                            "level": "CRITICAL",
                            "tag": f"指令涉及鎖定區 ({matched_locked})",
                            "detail": f"Shell 指令包含鎖定保護路徑 {matched_locked}。",
                        }
                    )
            if not matched_any:
                risk = _max_risk(risk, "MEDIUM")
                flags.append(
                    {
                        "level": "MEDIUM",
                        "tag": "執行本機 Shell 指令",
                        "detail": f"將於工作區執行：{cmd[:140]}",
                    }
                )
    elif tool_name == "web_fetch":
        risk = _max_risk(risk, "LOW")
    elif tool_name == "delegate_subagent":
        risk = _max_risk(risk, "LOW")
    elif tool_name.startswith("mcp__"):
        ann = mcp_annotations or {}
        if ann.get("destructiveHint"):
            risk = _max_risk(risk, "HIGH")
            flags.append(
                {
                    "level": "HIGH",
                    "tag": "MCP 破壞性工具 (destructiveHint)",
                    "detail": f"外部 MCP 工具 {tool_name} 標記為具破壞性，需人工確認。",
                }
            )
        elif ann.get("readOnlyHint") is True:
            risk = _max_risk(risk, "LOW")
        else:
            risk = _max_risk(risk, "MEDIUM")
            flags.append(
                {
                    "level": "MEDIUM",
                    "tag": "外部 MCP 工具呼叫",
                    "detail": f"呼叫未標記為純唯讀的外部 MCP 工具 {tool_name}。",
                }
            )
    else:
        risk = _max_risk(risk, "MEDIUM")

    # Determine final action based on approval_mode ("manual" | "auto" | "turbo")
    # - manual: LOW allow, MEDIUM/HIGH approve, CRITICAL block
    # - auto:   LOW/MEDIUM allow (workspace-safe & readonly), HIGH approve, CRITICAL block
    # - turbo:  LOW/MEDIUM/HIGH allow, CRITICAL block
    if hard_block or (risk == "CRITICAL" and cfg.block_critical_without_override):
        action = "block"
    elif cfg.approval_mode == "turbo":
        action = "allow"
    elif cfg.approval_mode == "auto":
        action = "approve" if risk in ("HIGH", "CRITICAL") else "allow"
    elif risk in ("HIGH", "CRITICAL"):
        action = "approve"
    elif risk == "MEDIUM" and cfg.require_approval_for_medium:
        action = "approve"
    else:
        action = "allow"

    summary = flags[0]["tag"] if flags else f"安全放行 ({tool_name})"
    return {
        "risk": risk,
        "action": action,
        "flags": flags,
        "summary": summary,
        "secret_hits": len(dlp_hits),
    }
