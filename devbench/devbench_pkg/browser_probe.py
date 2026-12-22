"""Python wrapper for Headless Chrome frontend inspection via cdp_audit.ts."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

CDP_SCRIPT = Path(__file__).parent / "cdp_audit.ts"


def find_chrome_binary() -> str | None:
    candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return c
    return None


def probe_frontend(
    url: str,
    *,
    screenshots_dir: Path | None = None,
    expected_text: str = "",
    timeout: float = 25.0,
) -> dict[str, Any]:
    chrome = find_chrome_binary()
    if not chrome:
        return {
            "ok": False,
            "skipped": True,
            "reason": "No Chrome/Chromium binary found",
            "rendered_expected_text": False,
            "console_errors": [],
            "page_errors": [],
            "failed_requests": [],
            "dom": {},
            "screenshots": {},
        }

    if screenshots_dir:
        screenshots_dir.mkdir(parents=True, exist_ok=True)

    cmd = ["bun", "run", str(CDP_SCRIPT), chrome, url, expected_text, str(screenshots_dir or "")]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        raw = res.stdout.strip().splitlines()
        if raw:
            return json.loads(raw[-1])
        return {
            "ok": False,
            "error": (res.stderr or "empty output")[-400:],
            "rendered_expected_text": False,
            "console_errors": [],
            "page_errors": [],
            "failed_requests": [],
            "dom": {},
            "screenshots": {},
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": str(exc),
            "rendered_expected_text": False,
            "console_errors": [],
            "page_errors": [],
            "failed_requests": [],
            "dom": {},
            "screenshots": {},
        }
