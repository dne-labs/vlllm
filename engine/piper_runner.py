from collections.abc import Iterator
from pathlib import Path
from typing import Protocol


class SpeechModel(Protocol):
    sample_rate: int

    def synthesize(self, text: str) -> Iterator[bytes]:
        """Yield mono signed 16-bit little-endian PCM."""


class PiperRunner:
    def __init__(self, model: Path, device: str):
        from piper import PiperVoice

        self.voice = PiperVoice.load(model, use_cuda=device == "cuda")
        if device == "cuda" and "CUDAExecutionProvider" not in self.voice.session.get_providers():
            raise RuntimeError("Piper could not initialize the ONNX Runtime CUDA provider")
        self.sample_rate = self.voice.config.sample_rate

    def synthesize(self, text: str) -> Iterator[bytes]:
        for chunk in self.voice.synthesize(text):
            yield chunk.audio_int16_bytes
