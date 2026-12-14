from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import threading
import webbrowser
from pathlib import Path

from finetune_fit.web_ui import create_server


def _find_chromium_app_browser() -> str | None:
    if sys.platform == "win32":
        candidates = [
            Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"))
            / "Microsoft"
            / "Edge"
            / "Application"
            / "msedge.exe",
            Path(os.environ.get("PROGRAMFILES", r"C:\Program Files"))
            / "Microsoft"
            / "Edge"
            / "Application"
            / "msedge.exe",
            Path(os.environ.get("PROGRAMFILES", r"C:\Program Files"))
            / "Google"
            / "Chrome"
            / "Application"
            / "chrome.exe",
            Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"))
            / "Google"
            / "Chrome"
            / "Application"
            / "chrome.exe",
        ]
        for c in candidates:
            if c.is_file():
                return str(c)
        return shutil.which("msedge") or shutil.which("chrome")
    if sys.platform == "darwin":
        mac_chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
        mac_edge = Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge")
        if mac_edge.is_file():
            return str(mac_edge)
        if mac_chrome.is_file():
            return str(mac_chrome)
        return None
    return shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("microsoft-edge")


def run_desktop_app(
    *,
    site_url: str = "https://finetune.tr",
    models_dir: str | None = None,
    port: int = 0,
    no_window: bool = False,
) -> int:
    server, state = create_server(host="127.0.0.1", port=port, site_url=site_url, models_dir=models_dir)
    actual_port = server.server_address[1]
    url = f"http://127.0.0.1:{actual_port}"

    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    profile_dir = tempfile.mkdtemp(prefix="finetune-fit-ui-")
    try:
        if no_window:
            state.shutdown_event.wait(timeout=300.0)
            return 0

        browser_bin = _find_chromium_app_browser()
        if browser_bin:
            proc = subprocess.Popen(
                [
                    browser_bin,
                    f"--app={url}",
                    "--window-size=1280,820",
                    f"--user-data-dir={profile_dir}",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--disable-extensions",
                ]
            )
            proc.wait()
        else:
            webbrowser.open(url)
            state.shutdown_event.wait()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        shutil.rmtree(profile_dir, ignore_errors=True)
    return 0
