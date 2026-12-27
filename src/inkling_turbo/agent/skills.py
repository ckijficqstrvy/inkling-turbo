# SPDX-License-Identifier: Apache-2.0
"""Agent Skills (agentskills.io 2026 Open Standard) Progressive-Disclosure Plugin System.

3-Tier Progressive Disclosure (keeps local M5 prompt tokens minimal):
- Tier 1 (Startup Discovery): Inject ONLY `name` + `description` (~40-80 tokens/skill)
  for enabled skills into `<AVAILABLE_SKILLS>`. Disabled skills cost 0 tokens.
- Tier 2 (On-Demand Activation): `load_skill(name)` loads the FULL `SKILL.md` body
  + lists available `references/` & `scripts/` when the model actually needs the skill.
- Tier 3 (Execution Resource): `read_skill_resource(name, rel_path)` loads bundled
  reference docs or templates strictly inside the skill's own directory.
"""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

_SKILL_NAME_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$")
_MAX_SKILL_READ_CHARS = 250_000

SKILL_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "load_skill",
            "description": "載入指定 Skill 的完整 SKILL.md 手冊與資源清單。",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string", "description": "Skill 名稱"}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_skill_resource",
            "description": "讀取指定 Skill 目錄下的附檔（如 references/ 或 scripts/）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Skill 名稱"},
                    "rel_path": {"type": "string", "description": "Skill 目錄內的相對路徑"},
                },
                "required": ["name", "rel_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "import_skill",
            "description": "從本機目錄或 SKILL.md 檔案路徑安全匯入並安裝 Skill 至工作區的 skills/ 目錄。",
            "parameters": {
                "type": "object",
                "properties": {
                    "source_path": {
                        "type": "string",
                        "description": "來源 Skill 資料夾路徑（內含 SKILL.md）或 SKILL.md 檔案完整路徑",
                    },
                },
                "required": ["source_path"],
            },
        },
    },
]


def _parse_yaml_frontmatter(raw: str) -> tuple[dict[str, Any], str]:
    """Zero-dependency YAML frontmatter parser supporting scalars, quoted strings, and 1-level maps."""
    text = raw.lstrip("\ufeff")
    if not text.startswith("---"):
        return {}, text
    lines = text.splitlines()
    end_idx = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx is None:
        return {}, text

    fm_lines = lines[1:end_idx]
    body = "\n".join(lines[end_idx + 1 :]).strip()
    meta: dict[str, Any] = {}
    cur_map_key: str | None = None

    for ln in fm_lines:
        if not ln.strip() or ln.strip().startswith("#"):
            continue
        if ln.startswith(("  ", "\t")) and cur_map_key and ":" in ln:
            sub_k, sub_v = ln.strip().split(":", 1)
            sub_val = sub_v.strip().strip('"').strip("'")
            if isinstance(meta.get(cur_map_key), dict):
                meta[cur_map_key][sub_k.strip()] = sub_val
            continue
        cur_map_key = None
        if ":" in ln:
            k, v = ln.split(":", 1)
            key = k.strip()
            val = v.strip()
            if not val:
                meta[key] = {}
                cur_map_key = key
            else:
                meta[key] = val.strip('"').strip("'")
    return meta, body


def validate_skill_frontmatter(meta: dict[str, Any], folder_name: str) -> list[str]:
    errs: list[str] = []
    name = str(meta.get("name") or "").strip()
    desc = str(meta.get("description") or "").strip()
    if not name:
        errs.append("缺少必填欄位 `name`")
    elif not _SKILL_NAME_RE.match(name) or "--" in name:
        errs.append(f"`name` 格式不符規範（僅限小寫英文、數字與單一連字號，最長 64 字）：{name}")
    elif name != folder_name:
        errs.append(f"`name` ({name}) 建議與資料夾名稱 ({folder_name}) 一致")
    if not desc:
        errs.append("缺少必填欄位 `description`")
    elif len(desc) > 1024:
        errs.append(f"`description` 超過 1024 字元上限 ({len(desc)})")
    compat = str(meta.get("compatibility") or "")
    if len(compat) > 500:
        errs.append("`compatibility` 超過 500 字元上限")
    return errs


class SkillsManager:
    """Discovers, validates, toggles, and progressively discloses Agent Skills under `skills/`."""

    def __init__(self, skills_dir: Path, config_path: Path) -> None:
        self.skills_dir = skills_dir
        self.config_path = config_path
        self._skills: dict[str, dict[str, Any]] = {}
        self.refresh()

    def _load_config(self) -> dict[str, Any]:
        if self.config_path.is_file():
            try:
                d = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(d, dict):
                    return d
            except Exception:
                pass
        return {"enabled": {}}

    def _save_config(self, cfg: dict[str, Any]) -> tuple[bool, str]:
        try:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            self.config_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
            return True, "Skills 設定已儲存"
        except Exception as exc:
            return False, str(exc)

    def refresh(self) -> list[dict[str, Any]]:
        cfg = self._load_config()
        enabled_map = cfg.get("enabled") if isinstance(cfg.get("enabled"), dict) else {}
        found: dict[str, dict[str, Any]] = {}
        if self.skills_dir.is_dir():
            for child in sorted(self.skills_dir.iterdir(), key=lambda p: p.name.lower()):
                if not child.is_dir():
                    continue
                md_path = child / "SKILL.md"
                if not md_path.is_file():
                    continue
                try:
                    raw = md_path.read_text(encoding="utf-8", errors="replace")
                    fm, body = _parse_yaml_frontmatter(raw)
                    name = str(fm.get("name") or child.name).strip()
                    desc = str(fm.get("description") or "").strip()
                    errs = validate_skill_frontmatter(fm, child.name)
                    enabled = bool(enabled_map.get(name, True))
                    resources = [
                        str(p.relative_to(child))
                        for p in sorted(child.rglob("*"))
                        if p.is_file() and p.name != "SKILL.md"
                    ][:40]
                    found[name] = {
                        "name": name,
                        "folder": child.name,
                        "path": str(md_path),
                        "description": desc,
                        "compatibility": str(fm.get("compatibility") or ""),
                        "enabled": enabled,
                        "valid": len(errs) == 0,
                        "errors": errs,
                        "body_chars": len(body),
                        "resources": resources,
                    }
                except Exception as exc:
                    found[child.name] = {
                        "name": child.name,
                        "folder": child.name,
                        "path": str(md_path),
                        "description": "",
                        "compatibility": "",
                        "enabled": False,
                        "valid": False,
                        "errors": [str(exc)],
                        "body_chars": 0,
                        "resources": [],
                    }
        self._skills = found
        return self.list_skills()

    def list_skills(self) -> list[dict[str, Any]]:
        return list(self._skills.values())

    def set_enabled(self, name: str, enabled: bool) -> tuple[bool, str]:
        self.refresh()
        if name not in self._skills:
            return False, f"找不到 Skill：{name}"
        cfg = self._load_config()
        enabled_map = cfg.setdefault("enabled", {})
        enabled_map[name] = bool(enabled)
        ok, msg = self._save_config(cfg)
        if not ok:
            return False, msg
        self._skills[name]["enabled"] = bool(enabled)
        return True, f"Skill「{name}」已{'啟用' if enabled else '停用'}"

    def create_skill(self, name: str, description: str, body: str) -> tuple[bool, str]:
        clean = name.strip().lower()
        if not _SKILL_NAME_RE.match(clean) or "--" in clean:
            return False, "Skill 名稱僅限小寫英文、數字與單一連字號"
        if not description.strip():
            return False, "Skill description 不可為空"
        target_dir = self.skills_dir / clean
        target_dir.mkdir(parents=True, exist_ok=True)
        content = f"---\nname: {clean}\ndescription: {description.strip()}\n---\n\n{body.strip()}\n"
        (target_dir / "SKILL.md").write_text(content, encoding="utf-8")
        self.refresh()
        return True, f"已建立 Skill「{clean}」"

    def import_skill(self, source_path: str) -> tuple[bool, str]:
        """Safely import a local skill directory or SKILL.md file into `skills/`."""
        raw_src = source_path.strip()
        if not raw_src:
            return False, "來源路徑不可為空"
        src = Path(os.path.expanduser(raw_src)).resolve()
        if not src.exists():
            return False, f"找不到來源路徑：{src}"

        if src.is_file():
            if src.name != "SKILL.md":
                return False, f"來源檔案必須為 SKILL.md（目前為 {src.name}）"
            src_dir = src.parent
            md_path = src
        elif src.is_dir():
            src_dir = src
            md_path = src / "SKILL.md"
            if not md_path.is_file():
                return False, f"目錄內找不到 SKILL.md：{src}"
        else:
            return False, f"無效的來源路徑：{src}"

        try:
            raw_md = md_path.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:
            return False, f"無法讀取 SKILL.md：{exc}"

        fm, _ = _parse_yaml_frontmatter(raw_md)
        raw_name = str(fm.get("name") or src_dir.name).strip().lower()
        clean = re.sub(r"[^a-z0-9-]+", "-", raw_name).strip("-")
        clean = re.sub(r"-{2,}", "-", clean)[:64]
        if not clean or not _SKILL_NAME_RE.match(clean):
            return False, f"Skill 名稱格式無效：{raw_name}"

        self.skills_dir.mkdir(parents=True, exist_ok=True)
        target_dir = (self.skills_dir / clean).resolve()
        try:
            target_dir.relative_to(self.skills_dir.resolve())
        except ValueError:
            return False, "拒絕寫入 skills 目錄外的路徑"

        if src_dir.resolve() == target_dir:
            self.refresh()
            return True, f"Skill「{clean}」已存在於 skills 目錄並已重新載入"

        try:
            if target_dir.exists():
                shutil.rmtree(target_dir)
            if src.is_file():
                # If user picked SKILL.md inside a dedicated skill folder, copy the whole folder;
                # if it's sitting in a shared folder with unrelated files, copy only SKILL.md.
                siblings = list(src_dir.iterdir())
                if len(siblings) <= 20 and src_dir.name.lower() in (clean, raw_name):
                    shutil.copytree(src_dir, target_dir)
                else:
                    target_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(md_path, target_dir / "SKILL.md")
            else:
                shutil.copytree(src_dir, target_dir)
        except Exception as exc:
            return False, f"複製 Skill 失敗：{exc}"

        self.refresh()
        meta = self._skills.get(clean)
        if meta and not meta.get("valid"):
            return True, f"已匯入 Skill「{clean}」（有格式提醒：{'；'.join(meta.get('errors') or [])}）"
        return True, f"已成功匯入並啟用 Skill「{clean}」"

    def delete_skill(self, name: str) -> tuple[bool, str]:
        self.refresh()
        meta = self._skills.get(name)
        if not meta:
            return False, f"找不到 Skill：{name}"
        target_dir = (self.skills_dir / meta["folder"]).resolve()
        try:
            target_dir.relative_to(self.skills_dir.resolve())
        except ValueError:
            return False, "拒絕刪除 skills 目錄外的路徑"
        shutil.rmtree(target_dir, ignore_errors=True)
        self.refresh()
        return True, f"已刪除 Skill「{name}」"

    def build_tier1_prompt_block(self) -> str:
        """Build compact Tier-1 discovery block for enabled valid skills."""
        enabled = [s for s in self._skills.values() if s.get("enabled") and s.get("valid")]
        if not enabled:
            return ""
        lines = ["<AVAILABLE_SKILLS>"]
        for s in enabled:
            lines.append(f"- {s['name']}: {s['description']}")
        lines.append("</AVAILABLE_SKILLS>")
        lines.append("若任務符合上述 Skill，請先呼叫 `load_skill(name)` 載入完整手冊後再執行。")
        return "\n".join(lines)

    def load_skill(self, name: str) -> dict[str, Any]:
        self.refresh()
        meta = self._skills.get(name)
        if not meta:
            return {"ok": False, "error": f"找不到 Skill：{name}"}
        if not meta.get("enabled"):
            return {"ok": False, "error": f"Skill「{name}」目前為停用狀態"}
        md_path = Path(meta["path"])
        raw = md_path.read_text(encoding="utf-8", errors="replace")
        _, body = _parse_yaml_frontmatter(raw)
        truncated = False
        if len(body) > _MAX_SKILL_READ_CHARS:
            body = body[:_MAX_SKILL_READ_CHARS] + f"\n\n[已達安全上限 {_MAX_SKILL_READ_CHARS} 字元，原檔共 {len(body)} 字元]"
            truncated = True
        return {
            "ok": True,
            "name": name,
            "path": str(md_path),
            "body": body,
            "truncated": truncated,
            "resources": meta.get("resources", []),
        }

    def read_skill_resource(self, name: str, rel_path: str) -> dict[str, Any]:
        self.refresh()
        meta = self._skills.get(name)
        if not meta:
            return {"ok": False, "error": f"找不到 Skill：{name}"}
        skill_root = (self.skills_dir / meta["folder"]).resolve()
        target = (skill_root / rel_path.lstrip("/")).resolve()
        try:
            target.relative_to(skill_root)
        except ValueError:
            return {"ok": False, "error": "安全邊界：拒絕讀取 Skill 目錄外的檔案"}
        if not target.is_file():
            return {"ok": False, "error": f"找不到資源檔案：{rel_path}"}
        content = target.read_text(encoding="utf-8", errors="replace")
        if len(content) > _MAX_SKILL_READ_CHARS:
            content = content[:_MAX_SKILL_READ_CHARS] + f"\n\n[已達安全上限 {_MAX_SKILL_READ_CHARS} 字元]"
        return {"ok": True, "name": name, "rel_path": rel_path, "content": content}
