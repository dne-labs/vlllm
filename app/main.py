import asyncio
import io
import os
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, Histogram, generate_latest
from pydantic import BaseModel

from engine.piper_runner import PiperRunner
from engine.whisper_runner import WhisperRunner
from engine.speech_engine import QueueFull, SpeechConfig, SpeechEngine, SpeechFailure

DEFAULT_MODEL = Path("en_US-lessac-medium.onnx")


class SpeechInput(BaseModel):
    model: str
    input: str
    voice: str = "default"
    response_format: Literal["wav", "pcm"] = "wav"


def create_app(
    model_path: Path,
    device: str,
    config: SpeechConfig,
    *,
    model_factory=PiperRunner,
    stt_model: str | None = None,
    stt_capacity: int = 4,
) -> FastAPI:
    model_id = model_path.stem

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        model = await asyncio.to_thread(model_factory, model_path, device)
        recognizer = None
        if stt_model:
            recognizer = await asyncio.to_thread(WhisperRunner, stt_model, device, stt_capacity)
        app.state.engine = SpeechEngine(model, config)
        app.state.recognizer = recognizer
        app.state.stt_latency = Histogram(
            "stt_request_seconds", "Successful STT latency including queue wait",
            registry=app.state.engine.metrics,
        )
        try:
            yield
        finally:
            await app.state.engine.close()
            if recognizer:
                await recognizer.close()

    app = FastAPI(title="Mini TTS Engine", lifespan=lifespan)

    if stt_model:

        @app.post("/v1/audio/transcriptions")
        async def transcribe(request: Request):
            media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if media_type != "application/octet-stream":
                raise HTTPException(415, "Send raw mono 16 kHz signed 16-bit little-endian PCM")
            audio = bytearray()
            try:
                async with asyncio.timeout(config.deadline):
                    async for chunk in request.stream():
                        if len(audio) + len(chunk) > 15 * 16_000 * 2:
                            raise HTTPException(413, "Audio must be at most 15 seconds")
                        audio.extend(chunk)
                    if not audio or len(audio) % 2:
                        raise HTTPException(422, "Expected a nonempty PCM16 request")
                    recognizer = app.state.recognizer
                    started = asyncio.get_running_loop().time()
                    task = asyncio.create_task(recognizer.transcribe(bytes(audio)))
                    try:
                        while not task.done():
                            if await request.is_disconnected():
                                raise HTTPException(499, "Client disconnected")
                            await asyncio.wait({task}, timeout=0.25)
                        text = task.result()
                    finally:
                        if not task.done():
                            task.cancel()
                            await asyncio.gather(task, return_exceptions=True)
            except QueueFull as exc:
                raise HTTPException(429, "STT queue is full", headers={"Retry-After": "1"}) from exc
            except TimeoutError as exc:
                raise HTTPException(504, "Transcription deadline exceeded") from exc
            app.state.stt_latency.observe(asyncio.get_running_loop().time() - started)
            return {"text": text}

    @app.get("/health")
    async def health():
        return {"status": "ok", "model": model_id, "device": device}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": model_id, "object": "model", "owned_by": "local"}]}

    @app.get("/metrics")
    async def metrics():
        return Response(
            generate_latest(app.state.engine.metrics),
            headers={"Content-Type": CONTENT_TYPE_LATEST},
        )

    @app.delete("/v1/audio/speech/{request_id}", status_code=204)
    async def cancel(request_id: str):
        if not app.state.engine.cancel(request_id):
            raise HTTPException(404, "No live speech request with that ID")
        return Response(status_code=204)

    @app.post("/v1/audio/speech")
    async def speech(body: SpeechInput, request: Request):
        engine = app.state.engine
        if body.model != model_id:
            raise HTTPException(404, f"Available model: {model_id}")
        if body.voice != "default":
            raise HTTPException(422, "Available voice: default")

        try:
            job = engine.submit(body.input)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except QueueFull as exc:
            raise HTTPException(429, "Speech queue is full", headers={"Retry-After": "1"}) from exc
        except SpeechFailure as exc:
            raise HTTPException(503, exc.outcome) from exc

        headers = {
            "X-Request-Id": job.request_id,
            "X-Audio-Sample-Rate": str(engine.model.sample_rate),
            "X-Audio-Channels": "1",
            "X-Audio-Sample-Format": "s16le",
            "X-Accel-Buffering": "no",
        }

        async def read_with_disconnect_check():
            while True:
                if await request.is_disconnected():
                    engine.cancel(job.request_id)
                    raise SpeechFailure("cancelled")
                try:
                    async with asyncio.timeout(0.25):
                        return await engine.read(job)
                except TimeoutError:
                    continue

        async def stream(first: bytes):
            try:
                yield first
                while (chunk := await engine.read(job)) is not None:
                    yield chunk
            finally:
                engine.cancel(job.request_id)

        handed_off = False
        try:
            first = await read_with_disconnect_check()
            if body.response_format == "pcm":
                handed_off = True
                return StreamingResponse(stream(first), media_type="application/octet-stream", headers=headers)

            output = io.BytesIO()
            with wave.open(output, "wb") as wav:
                wav.setparams((1, 2, engine.model.sample_rate, 0, "NONE", "not compressed"))
                wav.writeframesraw(first)
                while (chunk := await read_with_disconnect_check()) is not None:
                    wav.writeframesraw(chunk)
            return Response(output.getvalue(), media_type="audio/wav", headers=headers)
        except SpeechFailure as exc:
            status = {"deadline": 504, "cancelled": 409, "shutdown": 503, "empty": 422}
            raise HTTPException(status.get(exc.outcome, 500), f"Speech synthesis {exc.outcome}") from exc
        finally:
            if not handed_off:
                engine.cancel(job.request_id)

    return app


app = create_app(Path(os.environ.get("TTS_MODEL", DEFAULT_MODEL)), "cuda", SpeechConfig())
