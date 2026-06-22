"""Append-only JSONL logger for CallRecords.

Per CLAUDE.md: results are append-only. One JSONL file per run; every call
appended on its own line. fsync after each write so an interrupt loses
nothing more than the in-flight call.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path

from .base import CallRecord

logger = logging.getLogger(__name__)


class JSONLLogger:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Open in append-binary so writes are atomic at the OS level on POSIX.
        self._fh = open(self.path, "ab", buffering=0)
        self._lock = threading.Lock()
        self._n = 0

    def write(self, record: CallRecord) -> None:
        line = json.dumps(record.to_dict(), ensure_ascii=False) + "\n"
        with self._lock:
            self._fh.write(line.encode("utf-8"))
            os.fsync(self._fh.fileno())
            self._n += 1

    @property
    def n_written(self) -> int:
        return self._n

    def close(self) -> None:
        with self._lock:
            try:
                self._fh.close()
            except Exception:
                pass

    def __enter__(self) -> "JSONLLogger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
