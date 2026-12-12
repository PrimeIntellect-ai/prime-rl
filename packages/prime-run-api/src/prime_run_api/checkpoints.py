"""Read the uploader's commit protocol independently of trainer availability."""

from pathlib import Path

import obstore
from obstore.store import S3Store


class CheckpointStore:
    def __init__(self, url: str, endpoint: str, credentials: Path):
        self.url = url.rstrip("/")
        self.endpoint = endpoint
        self.credentials = credentials
        self._generation = None
        self._store = None

    async def list(self) -> dict[int, dict]:
        # Resolve the projected Secret once so all files come from the same rotation.
        directory = (self.credentials / "..data").resolve(strict=True)
        if self._generation != directory:
            self._store = S3Store.from_url(
                self.url,
                endpoint=self.endpoint,
                region="auto",
                access_key_id=(directory / "R2_ACCESS_KEY_ID").read_text().strip(),
                secret_access_key=(directory / "R2_SECRET_ACCESS_KEY").read_text().strip(),
                session_token=(directory / "R2_SESSION_TOKEN").read_text().strip(),
            )
            self._generation = directory
        steps = {}
        async for page in obstore.list(self._store, chunk_size=1000):
            for entry in page:
                record_object(steps, entry["path"], entry["size"], self.url, entry["last_modified"].isoformat())
        return steps


def merge_checkpoints(stored: dict[int, dict], live: list[dict], finished: bool) -> list[dict]:
    steps = stored.copy()
    for item in live:
        step = item["step"]
        if steps.get(step, {}).get("complete") or item.get("phase") == "ready":
            continue
        if item.get("phase") in {"uploading", "saving", "failed"}:
            steps[step] = item | {"complete": False, "storage_url": None}
        elif not finished and item.get("phase") == "downloading":
            steps[step] = item
    rows = []
    for step in sorted(steps)[-20:]:
        row = steps[step]
        if finished and not row["complete"]:
            row = row | {"phase": "failed", "transfer": None}
        rows.append(row)
    return rows


def record_object(steps: dict[int, dict], path: str, size: int, url: str, uploaded_at: str | None = None) -> None:
    directory, _, name = path.partition("/")
    number = directory.removeprefix("step_")
    if directory == number or not number.isdecimal() or not name or name.startswith("orchestrator/"):
        return
    if name in {"trainer/.metadata.uploading", "trainer/weights.metadata"}:
        return
    step = int(number)
    row = steps.setdefault(step, {"step": step, "complete": False, "phase": "uploading", "size_bytes": 0})
    row["size_bytes"] += size
    if name == "trainer/.metadata":
        if uploaded_at:
            row["uploaded_at"] = uploaded_at
        row.update(complete=True, phase="ready", storage_url=f"{url}/{directory}/")
