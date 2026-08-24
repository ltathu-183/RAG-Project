import json
import os
import threading
from datetime import datetime, timezone
from typing import Any


class AuditLogger:
    """Append-only JSONL events. It intentionally excludes queries and document text."""

    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def emit(self, event_type: str, **fields: Any) -> None:
        event = {"event_type": event_type, "timestamp": datetime.now(timezone.utc).isoformat(), **fields}
        line = json.dumps(event, ensure_ascii=False, sort_keys=True)
        with self._lock, open(self.path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
