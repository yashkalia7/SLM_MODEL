"""Thin, safe wrapper around the official Kaggle CLI (verified against kaggle 2.2.x).

- Credentials come from the environment (KAGGLE_API_TOKEN) or the CLI's own
  config (~/.kaggle/access_token, kaggle.json, `kaggle auth login`). They are
  never printed: all CLI output passes through `redact()`.
- No infinite retries: pushes are attempted at most `max_submit_attempts`
  times and quota errors stop the pipeline immediately.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

from infrastructure.utils import log, redact

TERMINAL_OK = {"COMPLETE"}
TERMINAL_BAD = {"ERROR", "CANCEL_ACKNOWLEDGED", "CANCEL_REQUESTED", "CANCELLED"}
QUOTA_HINTS = ("quota", "exceeded", "weekly limit", "accelerator is not available", "maximum number of")


class KaggleError(RuntimeError):
    pass


class QuotaExhausted(KaggleError):
    pass


def find_kaggle_exe() -> list:
    cand = Path(sys.executable).parent / ("kaggle.exe" if os.name == "nt" else "kaggle")
    if cand.exists():
        return [str(cand)]
    w = shutil.which("kaggle")
    if w:
        return [w]
    raise KaggleError("Kaggle CLI not found. Install it with:  pip install kaggle")


class KaggleRunner:
    def __init__(self, username: str, token: Optional[str] = None):
        self.username = username
        self.exe = find_kaggle_exe()
        self.env = dict(os.environ)
        if token:
            self.env["KAGGLE_API_TOKEN"] = token
        if username:
            self.env["KAGGLE_USERNAME"] = username
        self.env["PYTHONIOENCODING"] = "utf-8"

    # -------------------------------------------------------------- plumbing
    def _run(self, args: list, timeout: int = 600, check: bool = True) -> subprocess.CompletedProcess:
        p = subprocess.run(self.exe + args, env=self.env, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout)
        p.stdout, p.stderr = redact(p.stdout or ""), redact(p.stderr or "")
        if check and p.returncode != 0:
            raise KaggleError(f"kaggle {' '.join(args[:2])} failed ({p.returncode}): {(p.stderr or p.stdout).strip()[-800:]}")
        return p

    def version(self) -> str:
        return self._run(["--version"]).stdout.strip()

    def check_auth(self) -> bool:
        p = self._run(["kernels", "list", "--mine", "--page-size", "1"], check=False, timeout=120)
        text = (p.stdout + p.stderr).lower()
        if p.returncode != 0 or "authentication required" in text or "401" in text or "unauthorized" in text:
            return False
        return True

    # ---------------------------------------------------------------- kernels
    def push(self, kernel_dir: str, accelerator: Optional[str] = None, max_attempts: int = 2) -> dict:
        args = ["kernels", "push", "-p", str(kernel_dir)]
        if accelerator:
            args += ["--accelerator", accelerator]
        last = ""
        for attempt in range(1, max_attempts + 1):
            p = self._run(args, check=False, timeout=900)
            out = (p.stdout + "\n" + p.stderr).strip()
            last = out
            low = out.lower()
            if any(h in low for h in QUOTA_HINTS):
                raise QuotaExhausted(out[-600:])
            m = re.search(r"version\s+(\d+)", out, flags=re.IGNORECASE)
            if p.returncode == 0 and "error" not in low:
                url = re.search(r"https://www\.kaggle\.com/\S+", out)
                return {"version": int(m.group(1)) if m else None, "url": url.group(0) if url else None,
                        "output": out[-500:]}
            log(f"push attempt {attempt}/{max_attempts} failed: {out[-400:]}", "WARN")
            if attempt < max_attempts:
                time.sleep(30)
        raise KaggleError(f"kernel push failed after {max_attempts} attempts: {last[-600:]}")

    def status(self, kernel_ref: str) -> str:
        p = self._run(["kernels", "status", kernel_ref], check=False, timeout=120)
        out = p.stdout + p.stderr
        m = re.search(r'status\s+"?(?:KernelWorkerStatus\.)?([A-Za-z_]+)"?', out)
        if not m:
            raise KaggleError(f"could not parse status: {out.strip()[-300:]}")
        return m.group(1).upper()

    def logs(self, kernel_ref: str) -> str:
        p = self._run(["kernels", "logs", kernel_ref], check=False, timeout=300)
        return p.stdout

    def wait(self, kernel_ref: str, poll_sec: int = 60, max_hours: float = 12.5,
             grace_sec: int = 120, pushed_at: Optional[float] = None) -> str:
        """Poll until a terminal state. Transient CLI errors are tolerated a few
        times in a row; there is a hard overall deadline."""
        deadline = time.time() + max_hours * 3600
        pushed_at = pushed_at or time.time()
        last, errors, polls = None, 0, 0
        while time.time() < deadline:
            try:
                st = self.status(kernel_ref)
                errors = 0
            except Exception as e:  # network hiccup etc.
                errors += 1
                log(f"status check failed ({errors}/5): {e}", "WARN")
                if errors >= 5:
                    raise KaggleError("status polling failed 5 times in a row") from e
                time.sleep(poll_sec)
                continue
            polls += 1
            if st != last:
                log(f"kernel {kernel_ref}: {st}")
                last = st
            terminal = st in TERMINAL_OK or st in TERMINAL_BAD
            # right after a push the API may still report the previous version's final state
            if terminal and time.time() - pushed_at > grace_sec:
                return st
            if polls % 10 == 0 and st == "RUNNING":
                self._print_progress(kernel_ref)
            time.sleep(poll_sec)
        raise KaggleError(f"timed out after {max_hours}h waiting for {kernel_ref} (last status {last})")

    def _print_progress(self, kernel_ref: str) -> None:
        try:
            text = self.logs(kernel_ref)
            lines = []
            for raw in text.splitlines():
                try:
                    obj = json.loads(raw.rstrip(","))
                    raw = obj.get("data", raw) if isinstance(obj, dict) else raw
                except Exception:
                    pass
                for l in str(raw).splitlines():
                    if re.search(r"STAGE|\[train\]|'loss'|eval_loss|\[eval\]", l):
                        lines.append(l.strip())
            for l in lines[-4:]:
                log(f"  remote> {l[:200]}")
        except Exception:
            pass

    def download_output(self, kernel_ref: str, dest: str, file_pattern: Optional[str] = None) -> None:
        Path(dest).mkdir(parents=True, exist_ok=True)
        args = ["kernels", "output", kernel_ref, "-p", str(dest), "-o", "-q"]
        if file_pattern:
            args += ["--file-pattern", file_pattern]
        self._run(args, timeout=7200)

    # --------------------------------------------------------------- datasets
    def upload_resume_dataset(self, folder: str, slug: str, title: str) -> str:
        """Upload checkpoints as a PRIVATE Kaggle dataset so a new kernel run can resume."""
        ds_id = f"{self.username}/{slug}"
        meta = {"title": title, "id": ds_id, "licenses": [{"name": "CC0-1.0"}]}
        Path(folder, "dataset-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        p = self._run(["datasets", "status", ds_id], check=False, timeout=120)
        if "ready" in (p.stdout + p.stderr).lower():
            self._run(["datasets", "version", "-p", folder, "-m", "resume checkpoints", "-r", "zip", "-q"], timeout=7200)
        else:
            self._run(["datasets", "create", "-p", folder, "-r", "zip", "-q"], timeout=7200)
        return ds_id
