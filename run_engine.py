import argparse
import wave
from pathlib import Path


def synthesize(model_path: Path, texts: list[str], output_dir: Path) -> None:
    from engine.piper_runner import PiperRunner

    model = PiperRunner(model_path, "cuda")
    output_dir.mkdir(parents=True, exist_ok=True)
    for index, text in enumerate(texts, start=1):
        output_path = output_dir / f"{index:03d}.wav"
        with output_path.open("xb") as file, wave.open(file, "wb") as wav:
            wav.setparams((1, 2, model.sample_rate, 0, "NONE", "not compressed"))
            for chunk in model.synthesize(text):
                wav.writeframesraw(chunk)
        print(output_path)


def main():
    parser = argparse.ArgumentParser(description="Run speech inference on NVIDIA CUDA")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="Start the HTTP inference server")
    offline = commands.add_parser("synthesize", help="Generate WAV files from local text inputs")
    for command in (serve, offline):
        command.add_argument("model", type=Path, help="Path to the Piper .onnx voice")
        command.add_argument("--device", choices=["cuda"], default="cuda", help=argparse.SUPPRESS)

    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--max-queue", type=int, default=16)
    serve.add_argument("--max-active", type=int, default=4)
    serve.add_argument("--max-chars", type=int, default=2000)
    serve.add_argument("--deadline", type=float, default=30.0)
    serve.add_argument("--stt-model", help="Enable transcription with a faster-whisper model such as tiny.en")
    serve.add_argument("--stt-capacity", type=int, default=4, help="Maximum running and queued STT utterances")

    offline.add_argument("--text", action="append", required=True, help="Text to synthesize. Repeat for multiple inputs.")
    offline.add_argument("--output-dir", type=Path, default=Path("speech-output"))
    args = parser.parse_args()

    for path in (args.model, Path(f"{args.model}.json")):
        if not path.is_file():
            parser.error(f"Missing voice file: {path}")

    if args.command == "synthesize":
        if any(not text.strip() for text in args.text):
            offline.error("Each text input must contain non-whitespace characters")
        try:
            synthesize(args.model, args.text, args.output_dir)
        except (RuntimeError, OSError) as exc:
            offline.exit(1, f"Error: {exc}\n")
        return

    if args.stt_capacity < 1:
        serve.error("STT capacity must be positive")

    import uvicorn

    from app.main import create_app
    from engine.speech_engine import SpeechConfig

    try:
        config = SpeechConfig(args.max_queue, args.max_active, args.max_chars, args.deadline)
    except ValueError as exc:
        serve.error(str(exc))
    app = create_app(
        args.model, args.device, config, stt_model=args.stt_model,
        stt_capacity=args.stt_capacity,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
