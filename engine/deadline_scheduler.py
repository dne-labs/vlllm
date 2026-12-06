import asyncio
from dataclasses import dataclass
from itertools import count
from time import monotonic
from typing import Any, Literal


VoiceStage = Literal["asr", "tts"]


@dataclass(frozen=True)
class VoiceJob:
    job_id: str
    session_id: str
    stage: VoiceStage
    payload: Any

    enqueued_at: float
    deadline_at: float
    estimated_service_ms: float
    priority: int

    @property
    def remaining_slack_ms(self) -> float:
        """Estimated time left after accounting for this job's run time."""
        time_left_ms = (self.deadline_at - monotonic()) * 1000
        return time_left_ms - self.estimated_service_ms


class DeadlineScheduler:
    """
    Schedules ready ASR/TTS jobs by predicted slack.

    Predicted slack = time until deadline - estimated GPU service time.
    Smaller slack means the job is more urgent.
    """

    def __init__(self, max_pending_jobs: int = 256):
        if max_pending_jobs < 1:
            raise ValueError("max_pending_jobs must be at least 1")

        self._queue: asyncio.PriorityQueue = asyncio.PriorityQueue(
            maxsize=max_pending_jobs
        )
        self._sequence = count()

    async def submit(
        self,
        *,
        job_id: str,
        session_id: str,
        stage: VoiceStage,
        payload: Any,
        deadline_ms: float,
        estimated_service_ms: float,
        priority: int = 0,
    ) -> None:
        """Add one ready ASR or TTS job to the scheduling queue."""
        if not job_id or not session_id:
            raise ValueError("job_id and session_id cannot be empty")
        if stage not in ("asr", "tts"):
            raise ValueError("stage must be 'asr' or 'tts'")
        if deadline_ms <= 0:
            raise ValueError("deadline_ms must be positive")
        if estimated_service_ms <= 0:
            raise ValueError("estimated_service_ms must be positive")

        now = monotonic()
        deadline_at = now + deadline_ms / 1000

        job = VoiceJob(
            job_id=job_id,
            session_id=session_id,
            stage=stage,
            payload=payload,
            enqueued_at=now,
            deadline_at=deadline_at,
            estimated_service_ms=estimated_service_ms,
            priority=priority,
        )

        predicted_slack = deadline_at - estimated_service_ms / 1000

        # PriorityQueue sorts by the tuple:
        # 1. smallest predicted slack,
        # 2. highest priority when slack is equal,
        # 3. earliest submission when both are equal.
        self._queue.put_nowait(
            (
                predicted_slack,
                -priority,
                next(self._sequence),
                job,
            )
        )

    async def next_job(self) -> VoiceJob:
        """Wait until a job is ready, then return the most urgent one."""
        _, _, _, job = await self._queue.get()
        return job

    @property
    def pending_count(self) -> int:
        return self._queue.qsize()