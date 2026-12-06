from collections.abc import Iterator
from pathlib import Path
from typing import Protocol


class SpeechModel(Protocol):
    sample_rate: int

    def synthesize(self, text: str) -> Iterator[bytes]:
        """Yield mono signed 16-bit little-endian PCM."""


class PiperRunner:
    def __init__(self, model: Path, device: str):
        if device == "cuda":
            from onnxruntime import get_available_providers

            if "CUDAExecutionProvider" not in get_available_providers():
                raise RuntimeError(
                    "The ONNX Runtime CUDA provider is unavailable. "
                    "Install onnxruntime-gpu as described in the README."
                )

        from piper import PiperVoice

        self.voice = PiperVoice.load(model, use_cuda=device == "cuda")
        if device == "cuda" and "CUDAExecutionProvider" not in self.voice.session.get_providers():
            raise RuntimeError("Piper could not initialize the ONNX Runtime CUDA provider")
        if device == "cuda":
            self.voice.session.disable_fallback()
        self.sample_rate = self.voice.config.sample_rate

    def synthesize(self, text: str) -> Iterator[bytes]:
        for chunk in self.voice.synthesize(text):
            yield chunk.audio_int16_bytes
