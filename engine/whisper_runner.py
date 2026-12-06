import asyncio
from concurrent.futures import ThreadPoolExecutor

from engine.speech_engine import QueueFull


class WhisperRunner:
    """Bounded utterance recognition on one resident faster-whisper model."""

    sample_rate = 16_000

    def __init__(self, model: str, device: str, capacity: int):
        import numpy as np
        from faster_whisper import WhisperModel

        self.np = np
        self.model = WhisperModel(
            model, device=device, compute_type="float16" if device == "cuda" else "int8"
        )
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stt")
        self.capacity = capacity
        self.pending = 0

    def _transcribe(self, pcm: bytes) -> str:
        audio = self.np.frombuffer(pcm, dtype="<i2").astype(self.np.float32) / 32768
        segments, _ = self.model.transcribe(
            audio, beam_size=1, condition_on_previous_text=False
        )
        return " ".join(segment.text.strip() for segment in segments).strip()

    async def transcribe(self, pcm: bytes) -> str:
        if self.pending >= self.capacity:
            raise QueueFull
        loop = asyncio.get_running_loop()
        job = self.pool.submit(self._transcribe, pcm)
        self.pending += 1
        job.add_done_callback(lambda _: loop.call_soon_threadsafe(self._release))
        return await asyncio.wrap_future(job)

    def _release(self):
        self.pending -= 1

    async def close(self):
        await asyncio.to_thread(self.pool.shutdown, cancel_futures=True)
