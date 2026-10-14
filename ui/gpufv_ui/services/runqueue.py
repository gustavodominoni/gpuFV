"""A simple one-GPU run queue, persisted in ui/.runtime/queue.json.

The next queued case starts only when no solver process is running, only
while auto-start is switched on (off by default), and only while the UI
server runs. In dry-run mode the queue reports what it would start.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from ..adapter.launcher import ActionResult, start
from ..adapter.processes import SolverProcess
from ..config import RUNTIME_DIR, Config


@dataclass
class QueueItem:
    id: str
    case: str
    added: float
    status: str = "queued"       # queued | started | cancelled | failed
    note: str = ""
    started: float | None = None


class RunQueue:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or RUNTIME_DIR / "queue.json"
        self.lock = threading.Lock()
        self.items: list[QueueItem] = []
        self.auto_start = False
        self.last_start = 0.0
        self.cooldown = 90.0          # s after a start before the next may start
        self._dry_reported: set[str] = set()
        self.load()

    def load(self) -> None:
        try:
            d = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return
        items = []
        for x in d.get("items", []):
            try:
                items.append(QueueItem(**{k: x[k] for k in QueueItem.__dataclass_fields__ if k in x}))
            except TypeError:
                continue
        self.items = items
        self.auto_start = bool(d.get("auto_start", False))

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"auto_start": self.auto_start, "items": [asdict(i) for i in self.items]},
                                      indent=1))
            os.replace(tmp, self.path)
        except OSError:
            pass

    def add(self, case: Path, note: str = "") -> QueueItem:
        with self.lock:
            it = QueueItem(uuid.uuid4().hex[:8], str(case), time.time(), note=note)
            self.items.append(it)
            self.save()
            return it

    def queued(self) -> list[QueueItem]:
        return [i for i in self.items if i.status == "queued"]

    def remove(self, item_id: str) -> None:
        with self.lock:
            self.items = [i for i in self.items if i.id != item_id]
            self.save()

    def move(self, item_id: str, delta: int) -> None:
        with self.lock:
            idx = next((k for k, i in enumerate(self.items) if i.id == item_id), None)
            if idx is None:
                return
            j = max(0, min(len(self.items) - 1, idx + delta))
            self.items.insert(j, self.items.pop(idx))
            self.save()

    def clear_finished(self) -> None:
        with self.lock:
            self.items = [i for i in self.items if i.status == "queued"]
            self.save()

    def set_auto_start(self, on: bool) -> None:
        with self.lock:
            self.auto_start = on
            self._dry_reported.clear()
            self.save()

    def tick(self, cfg: Config, procs: dict[Path, SolverProcess], dry_run: bool) -> ActionResult | None:
        """Starts the next queued case when the GPU is free."""
        if not self.auto_start or procs or time.time() - self.last_start < self.cooldown:
            return None
        nxt = next(iter(self.queued()), None)
        if nxt is None:
            return None
        res = start(Path(nxt.case), cfg, dry_run=dry_run)
        if dry_run:
            if nxt.id in self._dry_reported:
                return None
            self._dry_reported.add(nxt.id)
            res.message = f"queue (dry run): would start {Path(nxt.case).name}"
            return res
        with self.lock:
            if res.ok and res.executed:
                nxt.status, nxt.started, nxt.note = "started", time.time(), res.message
                self.last_start = time.time()
            else:
                nxt.status, nxt.note = "failed", res.message
            self.save()
        return res
