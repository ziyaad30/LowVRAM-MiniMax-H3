"""Threaded generation jobs with block-level progress and cancellation."""
from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path
from typing import Callable


class GenerationJobManager:
    def __init__(self, pipeline_factory: Callable[[], object]):
        self._pipeline_factory = pipeline_factory
        self._pipeline = None
        self._lock = threading.RLock()
        self._job: dict | None = None
        self._thread: threading.Thread | None = None
        self._cancel_requested = threading.Event()

    def _get_pipeline(self):
        if self._pipeline is None:
            self._pipeline = self._pipeline_factory()
        return self._pipeline

    def start(self, arguments: dict) -> dict:
        with self._lock:
            if self._job and self._job.get("state") in {"queued", "running", "cancelling"}:
                raise RuntimeError("A generation job is already active.")
            self._cancel_requested.clear()
            job_id = uuid.uuid4().hex[:12]
            self._job = {
                "id": job_id, "state": "queued", "progress": 0, "total": 0,
                "elapsed_seconds": 0.0, "started_at": None,
                "result": None, "error": None,
            }
            self._thread = threading.Thread(
                target=self._run, args=(job_id, dict(arguments)),
                name=f"h3-generation-{job_id}", daemon=True,
            )
            self._thread.start()
            return {"id": job_id, "state": "queued"}

    def _run(self, job_id: str, arguments: dict) -> None:
        started = time.perf_counter()
        with self._lock:
            if not self._job or self._job["id"] != job_id:
                return
            self._job["state"] = "cancelling" if self._cancel_requested.is_set() else "running"
            self._job["started_at"] = time.time()

        def progress(completed: int, total: int) -> None:
            with self._lock:
                if self._job and self._job["id"] == job_id:
                    self._job["progress"] = int(completed)
                    self._job["total"] = int(total)
                    self._job["elapsed_seconds"] = time.perf_counter() - started

        try:
            pipeline = self._get_pipeline()
            if self._cancel_requested.is_set():
                pipeline.cancel()
            else:
                pipeline.reset_cancel()
            result = pipeline.generate(**arguments, progress_callback=progress)
            state, error = "completed", None
        except Exception as exc:
            if type(exc).__name__ == "GenerationCancelled":
                state, result, error = "cancelled", None, None
            else:
                state, result = "error", None
                error = f"{type(exc).__name__}: {exc}"
        finally:
            image_path = arguments.get("image_path")
            if image_path:
                try:
                    Path(image_path).unlink(missing_ok=True)
                except OSError:
                    pass
        with self._lock:
            if self._job and self._job["id"] == job_id:
                self._job.update({
                    "state": state, "result": result, "error": error,
                    "elapsed_seconds": time.perf_counter() - started,
                })

    def cancel(self) -> bool:
        with self._lock:
            if not self._job or self._job.get("state") not in {"queued", "running"}:
                return False
            self._cancel_requested.set()
            if self._job:
                self._job["state"] = "cancelling"
            pipeline = self._pipeline
        if pipeline is not None:
            pipeline.cancel()
        return True

    def status(self) -> dict:
        with self._lock:
            if self._job is None:
                return {"state": "idle", "progress": 0, "total": 0, "elapsed_seconds": 0.0}
            result = dict(self._job)
            if result.get("state") in {"running", "cancelling"} and result.get("started_at") is not None:
                result["elapsed_seconds"] = max(0.0, time.time() - result["started_at"])
            result.pop("started_at", None)
            return result
