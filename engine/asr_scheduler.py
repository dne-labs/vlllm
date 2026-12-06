from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class AudioChunk:
    session_id: str
    sequence: int
    pcm16: bytes
    sample_rate: int
    is_final: bool


@dataclass(frozen=True)
class ASRJob:
    chunk: AudioChunk
    # The ASR runner can use this to continue the session's model state.
    model_state: Any


@dataclass
class _Session:
    pending: deque[AudioChunk] = field(default_factory=deque)
    model_state: Any = None
    next_sequence: int = 0
    in_flight: bool = False
    ready: bool = False
    closed: bool = False
    current_chunk: AudioChunk | None = None


class StreamingASRScheduler:
    """
    Queues audio chunks and dispatches them fairly across sessions.

    It gives a session one chunk at a time. The ASR runner must complete that
    chunk before the same session can receive another one.
    """

    def __init__(self, sample_rate: int = 16_000):
        self.sample_rate = sample_rate
        self.sessions: dict[str, _Session] = {}
        self.ready_sessions: deque[str] = deque()
        self.condition = asyncio.Condition()

    def _mark_ready(self, session_id: str, session: _Session) -> None:
        if (
            session.pending
            and not session.in_flight
            and not session.ready
            and not session.closed
        ):
            session.ready = True
            self.ready_sessions.append(session_id)

    async def submit_chunk(
        self,
        session_id: str,
        pcm16: bytes,
        *,
        sample_rate: int = 16_000,
        is_final: bool = False,
    ) -> int:
        """Add one mono PCM16 chunk; return its sequence number."""
        if not session_id:
            raise ValueError("session_id cannot be empty")
        if sample_rate != self.sample_rate:
            raise ValueError(
                f"Expected {self.sample_rate} Hz audio, got {sample_rate} Hz"
            )
        if len(pcm16) % 2 != 0:
            raise ValueError("PCM16 audio must contain an even number of bytes")
        if not pcm16 and not is_final:
            raise ValueError("An empty chunk is only allowed when is_final=True")

        async with self.condition:
            session = self.sessions.setdefault(session_id, _Session())

            if session.closed:
                raise ValueError(f"Session {session_id!r} is closed")

            sequence = session.next_sequence
            session.next_sequence += 1

            session.pending.append(
                AudioChunk(
                    session_id=session_id,
                    sequence=sequence,
                    pcm16=pcm16,
                    sample_rate=sample_rate,
                    is_final=is_final,
                )
            )

            self._mark_ready(session_id, session)
            self.condition.notify_all()
            return sequence

    async def next_job(self) -> ASRJob:
        """Wait for the next audio chunk, using round-robin session order."""
        async with self.condition:
            while True:
                await self.condition.wait_for(
                    lambda: bool(self.ready_sessions)
                )

                while self.ready_sessions:
                    session_id = self.ready_sessions.popleft()
                    session = self.sessions.get(session_id)

                    # Ignore stale queue entries, for example after a session
                    # was closed while its ID was waiting in the queue.
                    if (
                        session is None
                        or session.closed
                        or session.in_flight
                        or not session.pending
                    ):
                        continue

                    session.ready = False
                    session.in_flight = True
                    session.current_chunk = session.pending.popleft()

                    return ASRJob(
                        chunk=session.current_chunk,
                        model_state=session.model_state,
                    )

    async def complete_job(self, job: ASRJob, new_model_state: Any) -> None:
        """Save updated ASR state and make the session eligible for its next chunk."""
        session_id = job.chunk.session_id

        async with self.condition:
            session = self.sessions.get(session_id)
            if session is None or not session.in_flight:
                raise ValueError("This session has no in-flight ASR job")
            if session.current_chunk != job.chunk:
                raise ValueError("Job does not match the in-flight chunk")

            session.model_state = new_model_state
            session.current_chunk = None
            session.in_flight = False

            if session.closed:
                del self.sessions[session_id]
            else:
                # Goes to the back of the ready queue, so other sessions
                # waiting for GPU time get their turn.
                self._mark_ready(session_id, session)

            self.condition.notify_all()

    async def retry_job(self, job: ASRJob) -> None:
        """Put a failed chunk back at the front of its session's queue."""
        session_id = job.chunk.session_id

        async with self.condition:
            session = self.sessions.get(session_id)
            if session is None or not session.in_flight:
                raise ValueError("This session has no in-flight ASR job")
            if session.current_chunk != job.chunk:
                raise ValueError("Job does not match the in-flight chunk")

            session.pending.appendleft(job.chunk)
            session.current_chunk = None
            session.in_flight = False

            self._mark_ready(session_id, session)
            self.condition.notify_all()

    async def close_session(self, session_id: str) -> None:
        """Discard queued audio and close a session."""
        async with self.condition:
            session = self.sessions.get(session_id)
            if session is None:
                return

            session.closed = True
            session.pending.clear()

            if not session.in_flight:
                del self.sessions[session_id]

            self.condition.notify_all()