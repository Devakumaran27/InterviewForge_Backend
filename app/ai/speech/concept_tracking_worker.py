"""Bounded asynchronous concept-tracking worker with latest-revision coalescing."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import logging

from app.ai.speech.concept_tracker import PreliminaryConceptObservation, PreliminaryConceptTracker

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _PendingSnapshot:
    recording_id: str
    question_id: str
    transcript: str
    revision: int


class ConceptTrackingWorker:
    """Single managed background worker coalescing superseded transcript revisions."""

    def __init__(
        self,
        tracker: PreliminaryConceptTracker | None,
        *,
        process_delay_seconds: float = 0.0,
    ) -> None:
        self._tracker = tracker
        self._process_delay = max(0.0, process_delay_seconds)
        self._latest_pending: _PendingSnapshot | None = None
        self._wakeup = asyncio.Event()
        self._processed_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._stopped = False
        self._processed_count = 0
        self._error_count = 0
        self._diagnostic_code = "tracking_active" if tracker is not None else "trusted_context_unavailable"

    @property
    def diagnostic_code(self) -> str:
        return self._diagnostic_code

    @property
    def processed_count(self) -> int:
        return self._processed_count

    @property
    def error_count(self) -> int:
        return self._error_count

    @property
    def latest_observations(self) -> list[PreliminaryConceptObservation]:
        return self._tracker.latest_observations if self._tracker is not None else []

    def start(self) -> None:
        if self._tracker is None or (self._task is not None and not self._task.done()):
            return
        self._stopped = False
        self._task = asyncio.create_task(self._run_loop(), name="voice-concept-tracker")

    def submit_revision(self, *, recording_id: str, question_id: str, transcript: str, revision: int) -> None:
        """Non-blocking latest-revision mailbox update; coalesces superseded updates."""
        if self._tracker is None or self._stopped:
            return
        if self._latest_pending is not None and revision <= self._latest_pending.revision:
            return
        self._latest_pending = _PendingSnapshot(
            recording_id=recording_id,
            question_id=question_id,
            transcript=transcript,
            revision=revision,
        )
        self._processed_event.clear()
        self._wakeup.set()

    async def wait_idle(self, *, timeout: float = 1.0) -> None:
        """Wait briefly for any currently queued snapshot to finish processing."""
        if self._tracker is None or self._latest_pending is None:
            return
        try:
            await asyncio.wait_for(self._processed_event.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            pass

    async def stop(self, *, freeze: bool = False) -> None:
        """Cancel worker cleanly and freeze or clear temporary observations."""
        self._stopped = True
        self._latest_pending = None
        if self._task is not None and not self._task.done():
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        self._task = None
        if self._tracker is not None:
            if freeze:
                self._tracker.freeze()
            else:
                self._tracker.clear()

    async def _run_loop(self) -> None:
        try:
            while not self._stopped:
                await self._wakeup.wait()
                self._wakeup.clear()
                while self._latest_pending is not None and not self._stopped:
                    snap = self._latest_pending
                    self._latest_pending = None
                    await self._process_snapshot(snap)
                self._processed_event.set()
        except asyncio.CancelledError:
            raise

    async def _process_snapshot(self, snap: _PendingSnapshot) -> None:
        if self._tracker is None:
            return
        try:
            if self._process_delay > 0:
                await asyncio.sleep(self._process_delay)
            self._tracker.evaluate_snapshot(
                recording_id=snap.recording_id,
                question_id=snap.question_id,
                transcript=snap.transcript,
                revision=snap.revision,
            )
            self._processed_count += 1
        except Exception:  # noqa: BLE001
            self._error_count += 1
            self._diagnostic_code = "concept_worker_error"
            logger.debug("Concept tracking worker isolated an internal error.")
