"""Append-only trace per process, with off-thread serialization and bounded backpressure."""

import atexit
import base64
import datetime
import decimal
import itertools
import json
import math
import os
from pathlib import Path
import queue
import threading
import time
import uuid


def json_value(value):
    if isinstance(value, (datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, (datetime.timedelta, decimal.Decimal)):
        return str(value)
    if isinstance(value, bytes):
        return {"base64": base64.b64encode(value).decode("ascii")}
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, uuid.UUID):
        return str(value)
    raise TypeError(f"Cannot trace {type(value)}")


class Trace:
    def __init__(self, directory, component):
        self.owner = os.getpid()
        self.flush_marker = Path(directory) / "finish.flush" if component.startswith("engine-") else None
        self.path = Path(directory) / f"{component}-{os.getpid()}-{uuid.uuid4().hex[:8]}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("x", encoding="utf-8", buffering=262144)
        self.queue = queue.Queue(512)
        self.error = None
        self.closed = False
        self.thread = threading.Thread(target=self._write, name="w3-trace", daemon=True)
        self.thread.start()
        self.emit("trace_open", schema_version=1, component=component, pid=os.getpid())
        atexit.register(self.close)

    def _put(self, item):
        while self.error is None:
            try:
                self.queue.put(item, timeout=0.2)
                return
            except queue.Full:
                continue
        raise RuntimeError(f"Failed to write {self.path}") from self.error

    def emit(self, event, **fields):
        if self.closed:
            raise RuntimeError("Trace is closed")
        self._put(dict(ts_ns=time.time_ns(), mono_ns=time.monotonic_ns(), event=event, **fields))

    def _write(self):
        seq = itertools.count()
        last_flush = time.monotonic()

        def flush():
            self.file.flush()
            if self.flush_marker and self.flush_marker.exists() and self.queue.empty():
                os.fsync(self.file.fileno())
                self.path.with_suffix(".flushed").touch()
                self.flush_marker = None

        try:
            while True:
                try:
                    item = self.queue.get(timeout=0.5)
                except queue.Empty:
                    flush()
                    continue
                if item is None:
                    break
                item["seq"] = next(seq)
                try:
                    line = json.dumps(item, separators=(",", ":"), default=json_value, allow_nan=False)
                except ValueError:
                    line = json.dumps(
                        finite_values(item), separators=(",", ":"), default=json_value, allow_nan=False
                    )
                self.file.write(line + "\n")
                if time.monotonic() - last_flush >= 0.5:
                    flush()
                    last_flush = time.monotonic()
        except BaseException as exc:
            self.error = exc
        finally:
            try:
                self.file.close()
            except OSError as exc:
                self.error = exc

    def close(self):
        if os.getpid() == self.owner and not self.closed:
            self.emit("trace_close")
            self.closed = True
            self._put(None)
            self.thread.join()
            atexit.unregister(self.close)
            if self.error:
                raise RuntimeError(f"Failed to write {self.path}") from self.error
            if self.flush_marker:
                self.path.with_suffix(".flushed").touch()


def finite_values(value):
    if isinstance(value, float) and not math.isfinite(value):
        return {"float": str(value)}
    if isinstance(value, dict):
        return {k: finite_values(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_values(v) for v in value]
    return value
