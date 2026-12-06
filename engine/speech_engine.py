import asyncio
import logging
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from time import monotonic
from uuid import uuid4

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

from engine.piper_runner import SpeechModel

logger = logging.getLogger(__name__)


class QueueFull(Exception):
    pass


class SpeechFailure(Exception):
    def __init__(self, outcome: str):
        self.outcome = outcome
        super().__init__(outcome)


@dataclass(frozen=True)
class SpeechConfig:
    max_queue: int = 16
    max_active: int = 4
    max_chars: int = 2000
    deadline: float = 30.0

    def __post_init__(self):
        if min(self.max_queue, self.max_active, self.max_chars) < 1 or not 0 < self.deadline < float("inf"):
            raise ValueError("Capacity limits and deadline must be positive and finite")


@dataclass
class SpeechRequest:
    request_id: str
    text: str
    created: float = field(default_factory=monotonic)
    started: float | None = None
    last_chunk: float | None = None
    audio_seconds: float = 0.0
    inference_seconds: float = 0.0
    stream: Iterator[bytes] | None = None
    chunk: bytes | None = None
    outcome: str | None = None
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    timer: asyncio.TimerHandle | None = None


class SpeechEngine:
    def __init__(self, model: SpeechModel, config: SpeechConfig):
        self.model = model
        self.config = config
        self.waiting: dict[str, SpeechRequest] = {}
        self.active: dict[str, SpeechRequest] = {}
        self.ready: dict[str, SpeechRequest] = {}
        self.wake = asyncio.Event()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts")
        self.closed = False
        self.metrics = CollectorRegistry()

        def histogram(name, description):
            return Histogram("tts_" + name, description, registry=self.metrics)

        self.queue_wait = histogram("queue_wait_seconds", "Wait before first model step")
        self.inference = histogram("inference_seconds", "Total model step wall time per request")
        self.first_audio = histogram("first_audio_seconds", "Admission to first generated audio")
        self.chunk_gap = histogram("chunk_gap_seconds", "Time between generated audio chunks")
        self.rtf = histogram("real_time_factor", "Model step wall time divided by audio duration")
        self.results = Counter(
            "tts_requests", "Request terminal outcomes", ["outcome"], registry=self.metrics
        )
        Gauge("tts_active", "Active requests", registry=self.metrics).set_function(lambda: len(self.active))
        Gauge("tts_waiting", "Queued requests", registry=self.metrics).set_function(lambda: len(self.waiting))
        Gauge("tts_model_steps", "In-flight model steps", registry=self.metrics).set_function(
            lambda: int(self.running is not None)
        )
        self.running: SpeechRequest | None = None
        self.worker = asyncio.create_task(self._run())

    def submit(self, text: str) -> SpeechRequest:
        text = text.strip()
        if not text or len(text) > self.config.max_chars:
            raise ValueError(f"Input must contain 1 to {self.config.max_chars} characters")
        if self.closed:
            raise SpeechFailure("shutdown")
        if len(self.active) >= self.config.max_active and len(self.waiting) >= self.config.max_queue:
            self.results.labels("rejected").inc()
            raise QueueFull
        req = SpeechRequest(uuid4().hex, text)
        req.timer = asyncio.get_running_loop().call_later(
            self.config.deadline, self._finish, req, "deadline"
        )
        if len(self.active) < self.config.max_active:
            self.active[req.request_id] = req
            self.ready[req.request_id] = req
        else:
            self.waiting[req.request_id] = req
        self.wake.set()
        return req

    def cancel(self, request_id: str) -> bool:
        req = self.waiting.get(request_id) or self.active.get(request_id)
        if req is None or req.outcome is not None:
            return False
        self._finish(req, "cancelled")
        return True

    def _finish(self, req: SpeechRequest, outcome: str):
        if req.outcome is not None:
            return
        req.outcome = outcome
        req.timer.cancel()
        req.chunk = None
        self.ready.pop(req.request_id, None)
        self.waiting.pop(req.request_id, None)
        req.changed.set()
        self.results.labels(outcome).inc()
        if req is not self.running:
            self._release(req)

    def _release(self, req: SpeechRequest):
        req.stream = None
        self.active.pop(req.request_id, None)
        if req.started is not None:
            self.inference.observe(req.inference_seconds)
        if req.outcome == "completed" and req.audio_seconds:
            self.rtf.observe(req.inference_seconds / req.audio_seconds)
        if self.waiting and not self.closed and len(self.active) < self.config.max_active:
            request_id = next(iter(self.waiting))
            waiting = self.waiting.pop(request_id)
            self.active[request_id] = waiting
            self.ready[request_id] = waiting
            self.wake.set()

    async def read(self, req: SpeechRequest) -> bytes | None:
        while req.chunk is None and req.outcome is None:
            req.changed.clear()
            await req.changed.wait()
        if req.outcome is not None:
            if req.outcome == "completed":
                return None
            raise SpeechFailure(req.outcome)
        chunk = req.chunk
        req.chunk = None
        self.ready[req.request_id] = req
        self.wake.set()
        return chunk

    def _step(self, req: SpeechRequest) -> bytes | None:
        if req.stream is None:
            req.stream = iter(self.model.synthesize(req.text))
        return next(req.stream, None)

    async def _run(self):
        loop = asyncio.get_running_loop()
        while not self.closed:
            if not self.ready:
                self.wake.clear()
                await self.wake.wait()
                continue
            req = self.ready.pop(next(iter(self.ready)))
            started = monotonic()
            if req.started is None:
                req.started = started
                self.queue_wait.observe(started - req.created)
            self.running = req
            failed = False
            try:
                chunk = await loop.run_in_executor(self.pool, self._step, req)
            except Exception:
                logger.exception("TTS model step failed")
                failed = True
            finished = monotonic()
            req.inference_seconds += finished - started
            self.running = None

            if req.outcome is not None:
                self._release(req)
            elif failed:
                self._finish(req, "failed")
            elif chunk is None:
                self._finish(req, "completed" if req.audio_seconds else "empty")
            elif chunk:
                if req.last_chunk is None:
                    self.first_audio.observe(finished - req.created)
                else:
                    self.chunk_gap.observe(finished - req.last_chunk)
                req.last_chunk = finished
                req.audio_seconds += len(chunk) / (2 * self.model.sample_rate)
                req.chunk = chunk
                req.changed.set()
            else:
                self.ready[req.request_id] = req

    async def close(self):
        self.closed = True
        for req in [*self.waiting.values(), *self.active.values()]:
            self._finish(req, "shutdown")
        self.wake.set()
        await self.worker
        self.pool.shutdown()
