import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Serve local speech inference over HTTP")
    parser.add_argument("command", choices=["serve"])
    parser.add_argument("model", type=Path, help="Path to the Piper .onnx voice")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-queue", type=int, default=16)
    parser.add_argument("--max-active", type=int, default=4)
    parser.add_argument("--max-chars", type=int, default=2000)
    parser.add_argument("--deadline", type=float, default=30.0)
    parser.add_argument("--stt-model", help="Enable transcription with a faster-whisper model such as tiny.en")
    parser.add_argument("--stt-capacity", type=int, default=4, help="Maximum running and queued STT utterances")
    args = parser.parse_args()
    if args.stt_capacity < 1:
        parser.error("STT capacity must be positive")

    from app.main import create_app
    from engine.speech_engine import SpeechConfig
    import uvicorn

    for path in (args.model, Path(f"{args.model}.json")):
        if not path.is_file():
            parser.error(f"Missing voice file: {path}")
    try:
        config = SpeechConfig(args.max_queue, args.max_active, args.max_chars, args.deadline)
    except ValueError as exc:
        parser.error(str(exc))
    app = create_app(
        args.model, args.device, config, stt_model=args.stt_model,
        stt_capacity=args.stt_capacity,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
