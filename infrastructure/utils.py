"""Shared helpers: config, credentials, secret redaction, pipeline state."""
from __future__ import annotations

import copy
import datetime as _dt
import json
import os
import re
from pathlib import Path
from typing import Any, Optional

import yaml

ROOT = Path(__file__).resolve().parent.parent
_SECRETS: set = set()


# ------------------------------------------------------------------ logging
def log(msg: str, level: str = "INFO") -> None:
    ts = _dt.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {level:5s} {redact(str(msg))}", flush=True)


def register_secret(value: Optional[str]) -> None:
    if value and len(value) >= 8:
        _SECRETS.add(value)


def redact(text: str) -> str:
    for s in _SECRETS:
        text = text.replace(s, "***")
    # generic token shapes, in case something unknown slips through
    text = re.sub(r"hf_[A-Za-z0-9]{20,}", "hf_***", text)
    text = re.sub(r"KGAT_[A-Za-z0-9]{16,}", "KGAT_***", text)
    return text


# ------------------------------------------------------------------- config
def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(project: str, smoke: bool = False, path: Optional[Path] = None) -> dict:
    path = Path(path or ROOT / "config.yaml")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if project not in raw.get("projects", {}):
        raise SystemExit(f"Project '{project}' not found in {path}. Available: {list(raw.get('projects', {}))}")
    cfg = copy.deepcopy(raw["projects"][project])
    cfg["defaults"] = raw.get("defaults", {})
    cfg["project"] = project
    cfg["is_smoke"] = bool(smoke)
    if smoke:
        s = cfg.get("smoke", {})
        cfg["training"] = _deep_merge(cfg["training"], {
            "max_steps": s.get("max_steps", 8),
            "eval_and_save_every_steps": s.get("eval_and_save_every_steps", 4),
            "max_train_minutes": s.get("max_train_minutes", 20),
        })
        cfg["data_limits"] = {"train": s.get("train_limit", 64), "validation": s.get("eval_limit", 24),
                              "test": s.get("eval_limit", 24)}
    else:
        cfg["data_limits"] = {}
    cfg["run_name"] = project + ("-smoke" if smoke else "")
    return cfg


def artifacts_dir(cfg: dict) -> Path:
    d = ROOT / "artifacts" / cfg["run_name"]
    d.mkdir(parents=True, exist_ok=True)
    return d


# -------------------------------------------------------------- credentials
def load_env_files(cfg: dict) -> list:
    """Load KEY=VALUE pairs from .env files into os.environ (never overriding
    variables that are already set). Returns the files that were read."""
    found = []
    for rel in cfg["defaults"].get("env_files", [".env"]):
        p = (ROOT / rel).resolve()
        if not p.is_file():
            continue
        found.append(str(p))
        for line in p.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$", line)
            if not m or line.strip().startswith("#"):
                continue
            key, val = m.group(1), m.group(2).strip().strip('"').strip("'")
            if key not in os.environ and val:
                os.environ[key] = val
    return found


def get_credential(cfg: dict, name: str) -> Optional[str]:
    for var in cfg["defaults"]["credentials"].get(name, []):
        v = os.environ.get(var)
        if v:
            v = v.strip()
            if name.endswith("username") and v.startswith("http"):
                v = v.rstrip("/").split("/")[-1]   # profile URL -> username
            if name.endswith("token"):
                register_secret(v)
            return v
    return None


# -------------------------------------------------------------------- state
class State:
    """Persistent pipeline state so `create_model.py` can be re-run/resumed."""

    def __init__(self, cfg: dict):
        self.path = artifacts_dir(cfg) / "state.json"
        self.data: dict = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self.data[key] = value
        self.data["updated_at"] = _dt.datetime.now().isoformat(timespec="seconds")
        self.path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")

    def step_done(self, step: str) -> bool:
        return self.data.get("steps", {}).get(step, {}).get("status") == "success"

    def mark(self, step: str, status: str, **info: Any) -> None:
        steps = self.data.setdefault("steps", {})
        steps[step] = {"status": status, "at": _dt.datetime.now().isoformat(timespec="seconds"), **info}
        self.set("steps", steps)


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
