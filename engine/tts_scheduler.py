from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TTSJob:
    session_id: str
    sequence: int
    turn_id: int
    text: str
    voice_id: str
    is_final: bool = False


@dataclass(frozen=True)
class TTSWorkItem:
    job: TTSJob
    model_state: Any
    cancel_event: asyncio.Event


@dataclass
class _Session:
    voice_id: str
    text_buffer: str = ""
    pending: deque[TTSJob] = field(default_factory=deque)
    model_state: Any = None
    next_sequence: int = 0
    turn_id: int = 0
    in_flight: bool = False
    ready: bool = False
    input_closed: bool = False
    closed: bool = False
    current_job: TTSJob | None = None
    current_cancel_event: asyncio.Event | None = None


class StreamingTTSScheduler:
    def __init__(self, max_chars_per_job: int = 160):
        if max_chars_per_job < 16:
            raise ValueError("max_chars_per_job must be at least 16")

        self.max_chars_per_job = max_chars_per_job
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

    def _take_text_chunks(
        self,
        session: _Session,
        flush: bool,
    ) -> list[str]:
        """Split buffered text at sentence boundaries or the size limit."""
        chunks = []
        buffer = session.text_buffer

        while buffer:
            punctuation_positions = [
                position
                for mark in ".!?\n"
                if (position := buffer.find(mark)) != -1
            ]
            sentence_end = min(punctuation_positions) + 1 if punctuation_positions else -1

            if 0 < sentence_end <= self.max_chars_per_job:
                cut_at = sentence_end
            elif len(buffer) >= self.max_chars_per_job:
                cut_at = buffer.rfind(" ", 0, self.max_chars_per_job + 1)
                if cut_at <= 0:
                    cut_at = self.max_chars_per_job
            elif flush:
                cut_at = len(buffer)
            else:
                break

            chunk = buffer[:cut_at].strip()
            buffer = buffer[cut_at:].lstrip()

            if chunk:
                chunks.append(chunk)

        session.text_buffer = buffer
        return chunks

    async def submit_text(
        self,
        session_id: str,
        text: str,
        *,
        voice_id: str,
        flush: bool = False,
    ) -> list[int]:
        """Add incoming text; return the sequence IDs of jobs created."""
        if not session_id or not voice_id:
            raise ValueError("session_id and voice_id cannot be empty")

        async with self.condition:
            session = self.sessions.get(session_id)

            if session is None:
                session = _Session(voice_id=voice_id)
                self.sessions[session_id] = session

            if session.closed:
                raise ValueError(f"Session {session_id!r} is closed")
            if session.voice_id != voice_id:
                raise ValueError("A session cannot change voice mid-stream")
            if session.input_closed:
                raise ValueError(
                    "This TTS turn is finished; call start_turn() first"
                )

            session.text_buffer += text
            chunks = self._take_text_chunks(session, flush)
            created_sequences = []

            for chunk in chunks:
                job = TTSJob(
                    session_id=session_id,
                    sequence=session.next_sequence,
                    turn_id=session.turn_id,
                    text=chunk,
                    voice_id=session.voice_id,
                )
                session.next_sequence += 1
                session.pending.append(job)
                created_sequences.append(job.sequence)

            if flush:
                # The runner uses this marker to finish the current TTS turn.
                final_job = TTSJob(
                    session_id=session_id,
                    sequence=session.next_sequence,
                    turn_id=session.turn_id,
                    text="",
                    voice_id=session.voice_id,
                    is_final=True,
                )
                session.next_sequence += 1
                session.pending.append(final_job)
                created_sequences.append(final_job.sequence)
                session.input_closed = True

            self._mark_ready(session_id, session)
            self.condition.notify_all()
            return created_sequences

    async def next_job(self) -> TTSWorkItem:
        """Wait for the next session's TTS chunk, scheduled round-robin."""
        async with self.condition:
            while True:
                await self.condition.wait_for(
                    lambda: bool(self.ready_sessions)
                )

                while self.ready_sessions:
                    session_id = self.ready_sessions.popleft()
                    session = self.sessions.get(session_id)

                    if (
                        session is None
                        or session.closed
                        or session.in_flight
                        or not session.pending
                    ):
                        continue

                    session.ready = False
                    session.in_flight = True
                    session.current_job = session.pending.popleft()
                    session.current_cancel_event = asyncio.Event()

                    return TTSWorkItem(
                        job=session.current_job,
                        model_state=session.model_state,
                        cancel_event=session.current_cancel_event,
                    )

    async def interrupt(self, session_id: str) -> int:
        """
        Interrupt the current TTS turn.

        Drops queued old-turn text, signals the in-flight job, and returns
        the new turn ID. New text can then be submitted immediately.
        """
        async with self.condition:
            session = self.sessions.get(session_id)
            if session is None:
                raise KeyError(f"Unknown TTS session {session_id!r}")

            session.turn_id += 1
            session.text_buffer = ""
            session.pending.clear()
            session.input_closed = False

            # The active GPU operation may not stop immediately. The runner
            # should check this event between inference/audio chunks.
            if session.current_cancel_event is not None:
                session.current_cancel_event.set()

            # Do not reuse old codec/model context for the new turn.
            session.model_state = None

            self.condition.notify_all()
            return session.turn_id

    async def complete_job(
        self,
        work_item: TTSWorkItem,
        new_model_state: Any,
    ) -> bool:
        """
        Mark a job complete.

        Returns False if it belonged to an interrupted/stale turn. The caller
        must then discard its generated audio.
        """
        job = work_item.job

        async with self.condition:
            session = self.sessions.get(job.session_id)
            if session is None or not session.in_flight:
                raise ValueError("This session has no in-flight TTS job")
            if session.current_job != job:
                raise ValueError("Job does not match the in-flight TTS job")

            is_current_turn = (
                not session.closed
                and job.turn_id == session.turn_id
                and not work_item.cancel_event.is_set()
            )

            if is_current_turn:
                session.model_state = new_model_state

            session.current_job = None
            session.current_cancel_event = None
            session.in_flight = False

            if session.closed:
                del self.sessions[job.session_id]
            else:
                # If a new turn arrived while the old GPU call was finishing,
                # schedule its queued jobs now.
                self._mark_ready(job.session_id, session)

            self.condition.notify_all()
            return is_current_turn

    async def retry_job(self, work_item: TTSWorkItem) -> bool:
        """Retry a failed job only if it still belongs to the current turn."""
        job = work_item.job

        async with self.condition:
            session = self.sessions.get(job.session_id)
            if session is None or not session.in_flight:
                raise ValueError("This session has no in-flight TTS job")
            if session.current_job != job:
                raise ValueError("Job does not match the in-flight TTS job")

            still_current = (
                not session.closed
                and job.turn_id == session.turn_id
                and not work_item.cancel_event.is_set()
            )

            session.current_job = None
            session.current_cancel_event = None
            session.in_flight = False

            if still_current:
                session.pending.appendleft(job)

            if session.closed:
                del self.sessions[job.session_id]
            else:
                self._mark_ready(job.session_id, session)

            self.condition.notify_all()
            return still_current

    async def is_current_turn(self, session_id: str, turn_id: int) -> bool:
        """Check before sending an audio chunk to the caller."""
        async with self.condition:
            session = self.sessions.get(session_id)
            return (
                session is not None
                and not session.closed
                and session.turn_id == turn_id
            )

    async def start_turn(self, session_id: str) -> int:
        """Start a fresh turn after a normal final flush."""
        async with self.condition:
            session = self.sessions.get(session_id)
            if session is None:
                raise KeyError(f"Unknown TTS session {session_id!r}")
            if not session.input_closed:
                raise ValueError("The previous TTS turn has not been flushed")
            if session.in_flight or session.pending:
                raise ValueError("The previous TTS turn is still processing")

            session.turn_id += 1
            session.input_closed = False
            session.model_state = None
            return session.turn_id

    async def close_session(self, session_id: str) -> None:
        """Cancel a session completely and discard its queued text."""
        async with self.condition:
            session = self.sessions.get(session_id)
            if session is None:
                return

            session.closed = True
            session.turn_id += 1
            session.text_buffer = ""
            session.pending.clear()

            if session.current_cancel_event is not None:
                session.current_cancel_event.set()

            if not session.in_flight:
                del self.sessions[session_id]

            self.condition.notify_all()