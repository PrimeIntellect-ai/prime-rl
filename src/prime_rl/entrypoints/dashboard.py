"""Launcher-side dashboard auto-start.

Every launcher registers its output dir in a shared registry and makes sure one
dashboard is running: every dashboard instance serves its own dirs plus the
registry (re-read live), so each new run shows up on one URL - one dashboard
per host per user. If a live daemon already exists, its URL is reused instead
of starting another. Discovery goes through
``~/.cache/prime-rl/dashboard/daemon.json`` (pid + actual url), which survives
port spillover. The daemon also carries the process title ``PRL::Dashboard``.

Kept free of ``dashboard``-extra imports on purpose: the launcher must work
without the extra (then it registers the dir and points at the missing extra
instead of spawning). ``main`` is the ``dashboard`` console script, delegating
to the actual server.
"""

import fcntl
import functools
import http.client
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from prime_rl.utils.logger import get_logger
from prime_rl.utils.pathing import CACHE_DIR

if TYPE_CHECKING:
    from prime_rl.configs.blocks.monitors import MonitorsConfig

STATE_DIR = CACHE_DIR / "dashboard"
DAEMON_FILE = STATE_DIR / "daemon.json"
DIRS_FILE = STATE_DIR / "dirs.json"
DAEMON_LOG = STATE_DIR / "daemon.log"
SPAWN_TIMEOUT_S = 10.0


@contextmanager
def registry_lock():
    """Serialize read-modify-write cycles on the shared registry files: concurrent
    launchers (or dashboard starts) must not drop each other's entries."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    with open(STATE_DIR / ".lock", "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        yield


def register_dirs(dirs: list[Path], *, resolved: bool = False) -> None:
    """Add dirs to the shared registry (idempotent, atomic)."""
    # Resolve each path once, before taking the shared launcher lock.
    paths = [str(d if resolved else d.resolve()) for d in dirs]
    with registry_lock():
        try:
            previous = json.loads(DIRS_FILE.read_text())
        except (OSError, ValueError, RecursionError):
            previous = []
        # The server reads a list of strings. Repair malformed entries even
        # when all requested paths are already present.
        known = [p for p in previous if isinstance(p, str)] if isinstance(previous, list) else []
        updated = list(dict.fromkeys(known + paths))
        if updated == previous:
            return
        tmp = DIRS_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(updated))
        tmp.replace(DIRS_FILE)


def find_daemon(timeout: float = 1.0) -> dict | None:
    """The live daemon's record ({pid, url, ...}), or None."""
    try:
        info = json.loads(DAEMON_FILE.read_text())
        pid, url = info["pid"], info["url"]
        if type(pid) is not int or pid <= 0 or not isinstance(url, str) or not url.startswith(("http://", "https://")):
            return None
        os.kill(pid, 0)
        if "instance" in info:
            with urllib.request.urlopen(f"{url}/api/health", timeout=timeout) as response:
                tag = response.headers.get("X-Prime-Dashboard")
                return info if response.status == 204 and tag and tag == info["instance"] else None
        # Older servers did not publish an instance tag. Request only
        # one header when supported and read just the dashboard prefix.
        with urllib.request.urlopen(f"{url}/api/runs?selected=", timeout=timeout) as response:
            if response.status == 200 and response.read(32).lstrip().startswith(b'{"output_dir":'):
                return info
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError, http.client.HTTPException):
        pass
    return None


def ensure_dashboard(output_dir: Path, logger) -> str | None:
    """Register the run's output dir and make sure one dashboard daemon serves it.

    Returns the dashboard URL (log it with ``log_run_links``), or None when no
    daemon could be found or started (missing extra, non-interactive session, or
    startup failure).
    """
    # The dir may not exist yet on a first run: create it up front, because the
    # daemon only serves registered dirs that exist (and refuses to start with none).
    output_dir.mkdir(parents=True, exist_ok=True)
    register_dirs([output_dir])
    daemon = find_daemon()
    if daemon is not None:
        return daemon["url"]
    if not sys.stdout.isatty():
        logger.warning("Non-interactive session - not auto-starting a dashboard (the output dir stays registered)")
        return None
    # The console script exists even without the extra, so check the actual imports.
    if importlib.util.find_spec("fastapi") is None or importlib.util.find_spec("uvicorn") is None:
        logger.warning("Dashboard extra not installed - install with `uv sync --extra dashboard`")
        return None
    binary = shutil.which("dashboard")
    if binary is None:
        logger.warning("Dashboard entry point not found - install with `uv sync --extra dashboard`")
        return None
    with open(DAEMON_LOG, "ab") as log_file:
        process = subprocess.Popen([binary], stdout=log_file, stderr=log_file, start_new_session=True)
    deadline = time.monotonic() + SPAWN_TIMEOUT_S
    while time.monotonic() < deadline:
        daemon = find_daemon()
        if daemon is not None:
            return daemon["url"]
        if process.poll() is not None:
            break
        time.sleep(0.25)
    logger.warning(f"Dashboard daemon did not come up - see {DAEMON_LOG}")
    return None


LINK_NAMES = {"prime": "Prime", "wandb": "W&B"}


def log_run_links(dashboard_url: str | None, links: Callable[[], dict[str, dict[str, str]]] | None = None) -> None:
    """Banner pointing at the dashboard and each monitor's run pages - meant as the
    launcher's last startup log. ``links`` blocks until the monitors published their
    links (the components open their pages after they start). Bound with ``console``
    so it reaches a console that only shows errors while the run is in flight."""
    logger = get_logger().bind(console=True).opt(raw=True, colors=True)
    printed = False

    def show(name: str, url: str, suffix: str) -> None:
        nonlocal printed
        lead = "" if printed else "\n"
        logger.info(f"{lead}  <b>{name:<9}</b> · <green><u>{url}</u></green>{suffix}\n")
        printed = True

    if dashboard_url is not None:
        show("Dashboard", dashboard_url, "")
    for monitor, urls in (links() if links is not None else {}).items():
        for label, url in urls.items():
            show(LINK_NAMES[monitor], url, f" ({label})" if len(urls) > 1 else "")
    if printed:
        logger.info("\n")


def run_links(
    run_dir: Path, attempt_log_dir: Path, monitors: "MonitorsConfig", stop: Callable[[], bool]
) -> Callable[[], dict[str, dict[str, str]]] | None:
    """The ``links`` argument of ``log_run_links``: waits for every monitor in
    ``monitors`` that is on and can open a page, keyed by its config field. A monitor turned off by its mode variable (``$PRIME_RUNS_MODE``, an offline
    or disabled ``$WANDB_MODE``) opens none; one without credentials fails its
    component, which ends the wait through ``stop``."""
    from prime_rl.utils.links import wait_for_links

    opens_pages = {
        "prime": monitors.prime is not None and (os.environ.get("PRIME_RUNS_MODE") or "online") == "online",
        "wandb": monitors.wandb is not None and os.environ.get("WANDB_MODE") not in ("offline", "disabled"),
    }
    waited = [key for key, opens in opens_pages.items() if opens]
    if not waited:
        return None
    return functools.partial(wait_for_links, run_dir, attempt_log_dir, waited, stop)


def main() -> None:
    from prime_rl.dashboard.server import main as server_main

    server_main()
