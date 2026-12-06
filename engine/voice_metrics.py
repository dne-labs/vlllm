from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from statistics import mean
from threading import Lock
from time import monotonic
from typing import Deque


@dataclass
class _JobTiming:
    """A job's timestamps as it moves through the inference engine."""

    session_id: str
    stage: str
    enqueued_at: float
    deadline_at: float | None = None
    started_at: float | None = None


class VoiceMetrics:
    """
    Collects recent inference timings and aggregate voice-engine counters.

    Supported stages include "asr" and "tts".
    All timestamps use monotonic time, so system clock changes won't
    affect duration calculations.
    """

    def __init__(self, sample_window: int = 2_000) -> None:
        self._lock = Lock()
        self._sample_window = sample_window

        # Active job timings, indexed by job_id.
        self._jobs: dict[str, _JobTiming] = {}

        # Request start times, used to measure first transcript/audio latency.
        self._request_started: dict[tuple[str, str], float] = {}

        # Remember which sessions already produced their first output.
        self._first_output_seen: set[tuple[str, str]] = set()

        # Last output time for measuring gaps between streamed chunks.
        self._last_output_at: dict[tuple[str, str], float] = {}

        # Bounded samples: memory use stays limited during long-running service.
        self._queue_wait_ms: dict[str, Deque[float]] = defaultdict(
            lambda: deque(maxlen=self._sample_window)
        )
        self._inference_ms: dict[str, Deque[float]] = defaultdict(
            lambda: deque(maxlen=self._sample_window)
        )
        self._rtf: dict[str, Deque[float]] = defaultdict(
            lambda: deque(maxlen=self._sample_window)
        )
        self._first_output_ms: dict[str, Deque[float]] = defaultdict(
            lambda: deque(maxlen=self._sample_window)
        )
        self._chunk_gap_ms: dict[str, Deque[float]] = defaultdict(
            lambda: deque(maxlen=self._sample_window)
        )

        self._completed_jobs: Counter[str] = Counter()
        self._deadline_misses: Counter[str] = Counter()
        self._failed_jobs: Counter[str] = Counter()

    def request_started(
        self,
        session_id: str,
        stage: str,
        *,
        at: float | None = None,
    ) -> None:
        """Call when an ASR or TTS request/turn begins."""

        timestamp = monotonic() if at is None else at
        key = (session_id, stage)

        with self._lock:
            self._request_started[key] = timestamp
            self._first_output_seen.discard(key)
            self._last_output_at.pop(key, None)

    def job_queued(
        self,
        job_id: str,
        session_id: str,
        stage: str,
        *,
        deadline_at: float | None = None,
        at: float | None = None,
    ) -> None:
        """Call when the scheduler accepts a job into its queue."""

        timestamp = monotonic() if at is None else at

        with self._lock:
            self._jobs[job_id] = _JobTiming(
                session_id=session_id,
                stage=stage,
                enqueued_at=timestamp,
                deadline_at=deadline_at,
            )

    def job_started(self, job_id: str, *, at: float | None = None) -> None:
        """Call immediately before the model runner starts inference."""

        timestamp = monotonic() if at is None else at

        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return

            job.started_at = timestamp
            wait_ms = max(0.0, timestamp - job.enqueued_at) * 1_000
            self._queue_wait_ms[job.stage].append(wait_ms)

    def job_completed(
        self,
        job_id: str,
        *,
        audio_duration_s: float,
        at: float | None = None,
    ) -> None:
        """
        Call when inference for this audio job finishes.

        For ASR, audio_duration_s is the input audio duration.
        For TTS, audio_duration_s is the generated audio duration.
        """

        timestamp = monotonic() if at is None else at

        with self._lock:
            job = self._jobs.pop(job_id, None)
            if job is None or job.started_at is None:
                return

            inference_s = max(0.0, timestamp - job.started_at)
            self._inference_ms[job.stage].append(inference_s * 1_000)
            self._completed_jobs[job.stage] += 1

            # RTF = time spent computing / audio duration.
            # RTF below 1 means processing is faster than real time.
            if audio_duration_s > 0:
                self._rtf[job.stage].append(inference_s / audio_duration_s)

            if job.deadline_at is not None and timestamp > job.deadline_at:
                self._deadline_misses[job.stage] += 1

    def job_failed(self, job_id: str) -> None:
        """Call when a job fails permanently, after retry handling is done."""

        with self._lock:
            job = self._jobs.pop(job_id, None)
            if job is not None:
                self._failed_jobs[job.stage] += 1

    def output_emitted(
        self,
        session_id: str,
        stage: str,
        *,
        at: float | None = None,
    ) -> None:
        """
        Call when the engine emits an ASR transcript chunk or TTS audio chunk.

        The first emission measures time-to-first-transcript/audio.
        Later emissions measure the gap between streamed chunks.
        """

        timestamp = monotonic() if at is None else at
        key = (session_id, stage)

        with self._lock:
            request_start = self._request_started.get(key)

            if key not in self._first_output_seen:
                if request_start is not None:
                    latency_ms = max(0.0, timestamp - request_start) * 1_000
                    self._first_output_ms[stage].append(latency_ms)
                self._first_output_seen.add(key)
            else:
                previous_output = self._last_output_at.get(key)
                if previous_output is not None:
                    gap_ms = max(0.0, timestamp - previous_output) * 1_000
                    self._chunk_gap_ms[stage].append(gap_ms)

            self._last_output_at[key] = timestamp

    def end_session(self, session_id: str) -> None:
        """Remove per-session timing state when a voice session ends."""

        with self._lock:
            keys = [key for key in self._request_started if key[0] == session_id]
            for key in keys:
                self._request_started.pop(key, None)
                self._first_output_seen.discard(key)
                self._last_output_at.pop(key, None)

            job_ids = [
                job_id
                for job_id, job in self._jobs.items()
                if job.session_id == session_id
            ]
            for job_id in job_ids:
                self._jobs.pop(job_id, None)

    @staticmethod
    def _summary(values: Deque[float]) -> dict[str, float | int]:
        samples = list(values)
        if not samples:
            return {"count": 0, "avg": 0.0, "p95": 0.0}

        ordered = sorted(samples)
        p95_index = max(0, int(0.95 * len(ordered)) - 1)

        return {
            "count": len(samples),
            "avg": round(mean(samples), 2),
            "p95": round(ordered[p95_index], 2),
        }

    def snapshot(self) -> dict[str, object]:
        """Return a plain dictionary that can be logged or exposed by an API."""

        with self._lock:
            stages = (
                set(self._completed_jobs)
                | set(self._queue_wait_ms)
                | set(self._inference_ms)
                | set(self._rtf)
                | set(self._first_output_ms)
                | set(self._chunk_gap_ms)
                | set(self._deadline_misses)
                | set(self._failed_jobs)
            )

            result: dict[str, object] = {}

            for stage in sorted(stages):
                result[stage] = {
                    "completed_jobs": self._completed_jobs[stage],
                    "failed_jobs": self._failed_jobs[stage],
                    "deadline_misses": self._deadline_misses[stage],
                    "queue_wait_ms": self._summary(self._queue_wait_ms[stage]),
                    "inference_ms": self._summary(self._inference_ms[stage]),
                    "real_time_factor": self._summary(self._rtf[stage]),
                    "time_to_first_output_ms": self._summary(
                        self._first_output_ms[stage]
                    ),
                    "output_chunk_gap_ms": self._summary(
                        self._chunk_gap_ms[stage]
                    ),
                }

            return result