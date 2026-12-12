"""Structured progress for run viewers. Reporting never waits for the network."""

import os
import threading
import time
from functools import lru_cache
from queue import Empty, Full, Queue


def report_progress(
    stage: str,
    *,
    current: int | None = None,
    total: int | None = None,
    step: int | None = None,
    name: str | None = None,
    component: str | None = None,
    rate: int | None = None,
) -> None:
    reporter = _reporter()
    if reporter is None:
        return
    reporter.send(
        {
            "stage": stage,
            "component": component or reporter.component,
            "current": current,
            "total": total,
            "step": step,
            "name": name,
            "rate": rate,
            "timestamp": time.time(),
        }
    )


class _Reporter:
    def __init__(self, url: str, token: str, component: str):
        self.url = url.rstrip("/") + "/v1/progress"
        self.token = token
        self.component = component
        self.queue = Queue(maxsize=64)
        threading.Thread(target=self._send, name="run-progress", daemon=True).start()

    def send(self, event: dict) -> None:
        try:
            self.queue.put_nowait(event)
        except Full:
            # Prefer fresh observations when the server is unavailable.
            try:
                self.queue.get_nowait()
            except Empty:
                pass
            try:
                self.queue.put_nowait(event)
            except Full:
                pass

    def _send(self) -> None:
        import httpx

        headers = {"X-Prime-Admin-Token": self.token}
        with httpx.Client(headers=headers, timeout=1, trust_env=False) as client:
            while True:
                event = self.queue.get()
                try:
                    client.post(self.url, json=event)
                except httpx.TransportError:
                    continue


@lru_cache(maxsize=1)
def _reporter() -> _Reporter | None:
    url = os.getenv("PRIME_RUN_API_URL")
    token = os.getenv("PRIME_RUN_PROGRESS_TOKEN")
    component = os.getenv("PRIME_RUN_COMPONENT")
    if not url or not token or not component or os.getenv("RANK", "0") != "0":
        return None
    return _Reporter(url, token, component)
