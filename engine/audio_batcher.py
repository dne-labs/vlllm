from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
from time import monotonic
from typing import Any, Literal


AudioStage = Literal["asr", "tts"]


@dataclass(frozen=True)
class BatchKey:
    stage: AudioStage
    model_id: str
    sample_rate: int
    length_bucket: int
    voice_id: str | None = None


@dataclass(frozen=True)
class AudioBatchItem:
    job_id: str
    session_id: str
    stage: AudioStage
    model_id: str
    payload: Any

    sample_rate: int
    length_bucket: int
    voice_id: str | None = None

    # Optional deadline from the deadline scheduler.
    deadline_at: float | None = None

    # TTS jobs can pass the cancellation event from TTSWorkItem.
    cancel_event: asyncio.Event | None = None

    @property
    def batch_key(self) -> BatchKey:
        return BatchKey(
            stage=self.stage,
            model_id=self.model_id,
            sample_rate=self.sample_rate,
            length_bucket=self.length_bucket,
            voice_id=self.voice_id if self.stage == "tts" else None,
        )

    @property
    def cancelled(self) -> bool:
        return (
            self.cancel_event is not None
            and self.cancel_event.is_set()
        )


class AudioBatcher:
    """
    Collects compatible ASR or TTS jobs into small batches.

    A group waits at most max_wait_ms for additional compatible jobs.
    Cancelled jobs are discarded before a batch is returned.
    """

    def __init__(
        self,
        max_batch_size: int = 8,
        max_wait_ms: float = 5.0,
    ):
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be at least 1")
        if max_wait_ms < 0:
            raise ValueError("max_wait_ms cannot be negative")

        self.max_batch_size = max_batch_size
        self.max_wait_seconds = max_wait_ms / 1000

        self._groups: dict[BatchKey, deque[AudioBatchItem]] = {}
        self._group_started_at: dict[BatchKey, float] = {}
        self._condition = asyncio.Condition()

    async def submit(self, item: AudioBatchItem) -> None:
        """Add one ready ASR or TTS job to its compatible group."""
        if not item.job_id or not item.session_id or not item.model_id:
            raise ValueError("job_id, session_id, and model_id are required")
        if item.stage not in ("asr", "tts"):
            raise ValueError("stage must be 'asr' or 'tts'")
        if item.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if item.length_bucket < 0:
            raise ValueError("length_bucket cannot be negative")
        if item.stage == "tts" and not item.voice_id:
            raise ValueError("TTS jobs must specify a voice_id")
        if item.cancelled:
            return

        async with self._condition:
            key = item.batch_key
            group = self._groups.setdefault(key, deque())

            if not group:
                self._group_started_at[key] = monotonic()

            group.append(item)
            self._condition.notify_all()

    def _discard_cancelled(self) -> None:
        """Remove cancelled jobs and empty groups."""
        empty_keys = []

        for key, group in self._groups.items():
            kept = [item for item in group if not item.cancelled]
            group.clear()
            group.extend(kept)

            if not group:
                empty_keys.append(key)

        for key in empty_keys:
            self._groups.pop(key, None)
            self._group_started_at.pop(key, None)

    async def next_batch(self) -> list[AudioBatchItem]:
        """Wait briefly for compatible jobs, then return one batch."""
        async with self._condition:
            while True:
                self._discard_cancelled()

                if not self._groups:
                    await self._condition.wait()
                    continue

                now = monotonic()

                # Pick the group that has waited the longest.
                key = min(
                    self._groups,
                    key=lambda group_key: self._group_started_at[group_key],
                )
                group = self._groups[key]
                age = now - self._group_started_at[key]
                remaining_wait = self.max_wait_seconds - age

                # Give more compatible jobs a brief chance to arrive.
                if (
                    len(group) < self.max_batch_size
                    and remaining_wait > 0
                ):
                    try:
                        await asyncio.wait_for(
                            self._condition.wait(),
                            timeout=remaining_wait,
                        )
                    except asyncio.TimeoutError:
                        pass
                    continue

                batch = []
                while group and len(batch) < self.max_batch_size:
                    item = group.popleft()
                    if not item.cancelled:
                        batch.append(item)

                if group:
                    self._group_started_at[key] = monotonic()
                else:
                    self._groups.pop(key, None)
                    self._group_started_at.pop(key, None)

                # Within this batch, run the earliest deadlines first.
                batch.sort(
                    key=lambda item: (
                        item.deadline_at
                        if item.deadline_at is not None
                        else float("inf")
                    )
                )

                if batch:
                    return batch

    @property
    def pending_count(self) -> int:
        return sum(len(group) for group in self._groups.values())