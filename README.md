# Mini TTS Engine

An educational, vLLM-inspired speech inference server. Load a local Piper voice and send HTTP requests to get WAV files or streamed PCM audio. Requires Python 3.11 or later.

## Quickstart

### Install for NVIDIA CUDA

Use Linux, Python 3.12, and one NVIDIA GPU with a working driver, CUDA 12.8, and cuDNN 9. Check that `nvidia-smi` lists your GPU. The commands below use the ONNX Runtime 1.26 CUDA 12 build. [ONNX Runtime CUDA requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)

Run these commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pip uninstall -y onnxruntime
python -m pip install 'onnxruntime-gpu>=1.26,<1.27'
python -m piper.download_voices en_US-lessac-medium
```

Piper declares the CPU distribution as a dependency. The installation steps replace it with the GPU distribution, which provides the same `onnxruntime` module. If you reinstall this package or add the optional STT dependencies later, repeat the runtime replacement before starting the engine.

### Run offline inference

```bash
CUDA_VISIBLE_DEVICES=0 mini-tts synthesize en_US-lessac-medium.onnx \
  --text "Hello from Mini TTS." \
  --text "This is a second input." \
  --output-dir speech-output
```

The command loads the model once and generates `001.wav` and `002.wav` in order. Use a new output directory for another run or move the existing WAV files first.

### Start the HTTP server

```bash
CUDA_VISIBLE_DEVICES=0 mini-tts serve en_US-lessac-medium.onnx
```

Keep the ONNX model and its `.onnx.json` configuration file in the same directory. This example uses an English voice. See the model card for the voice's terms. [Lessac voice model card](https://huggingface.co/rhasspy/piper-voices/blob/main/en/en_US/lessac/medium/MODEL_CARD)

```bash
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"en_US-lessac-medium","input":"Hello. This is my speech server."}' \
  -o speech.wav
```

Open `speech.wav` in an audio player. To stream audio, add `"response_format":"pcm"` to the request and use `curl --no-buffer`. PCM is mono, signed 16-bit little-endian. Read the sample rate from the `X-Audio-Sample-Rate` response header. WAV responses arrive after synthesis completes. See `/docs` for the request schema.

To cancel a PCM request, read the `X-Request-Id` response header and send `DELETE /v1/audio/speech/{request_id}`. Once streaming starts, cancellation, failure, or a deadline can truncate the response.

## How the engine works

| Problem | How the engine handles it |
| --- | --- |
| Loading a model for each request adds latency | `PiperRunner` loads one ONNX session at startup and shares it across clients. Piper VITS synthesizes audio sentence by sentence. Each request holds an iterator and can buffer one PCM chunk. [Piper training](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/TRAINING.md) · [Piper Python API](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/API_PYTHON.md) |
| Long requests can monopolize the worker | One worker rotates among ready requests at sentence boundaries. While request A has audio buffered, the worker can run a model step for request B. The server runs one TTS model step at a time. |
| Unbounded load increases memory use and latency | Set `--max-active`, `--max-queue`, `--max-chars`, and `--deadline`. For example, `--max-active 2 --max-queue 4` allows two active and four waiting requests. The next request receives HTTP 429. The deadline starts when the request is admitted. |
| Failed or disconnected requests can hold resources | The engine records each request's final outcome once and discards its queued work and buffered audio. If an ONNX call is running, the engine releases the iterator when the call returns. The model session stays loaded for subsequent requests. |
| Performance needs to be measured | `/metrics` reports queue wait, model time, time to first audio, chunk gaps, synthesis real-time factor (RTF), active and waiting requests, and outcomes. For example, `tts_requests_total{outcome="deadline"}` counts expired requests. The benchmark measures client-side timing. |

## GPU setup and capacity

Both CLI commands require the ONNX Runtime CUDA provider. They fail at startup if the CUDA provider cannot initialize. Use `CUDA_VISIBLE_DEVICES` to select the GPU.

When estimating GPU memory, include the resident model and session, peak runtime workspace, active request buffers, and a safety reserve. The ONNX file gives the serialized model size. Measure GPU memory at idle and under load with representative inputs. A PCM buffer uses `audio_seconds × sample_rate × 2` bytes, and WAV responses buffer the complete audio before sending it. The exported ONNX model determines the data type. The current TTS adapter has no paged KV cache, tensor batching, token-level decoding, or weight quantization. CUDA inference and per-GPU capacity still need validation on an NVIDIA host.

```bash
python benchmarks/benchmark.py --concurrency 1 2 4 8 --requests 20
```

The benchmark reports p50 and p95 latency, time to first audio, transport read gaps, end-to-end RTF, throughput, and failures at each concurrency level. When local `nvidia-smi` is available, it also reports peak sampled device memory. Network buffering can change how audio chunks appear in client reads. Test short and long inputs against your latency targets when estimating GPU capacity.

## Optional speech-to-text inference

```bash
python -m pip install -e '.[stt]'
python -m pip uninstall -y onnxruntime
python -m pip install --force-reinstall --no-deps 'onnxruntime-gpu>=1.26,<1.27'
CUDA_VISIBLE_DEVICES=0 mini-tts serve en_US-lessac-medium.onnx --stt-model tiny.en
```

With `--stt-model`, the server loads a faster-whisper model alongside Piper. The `tiny.en` example recognizes English audio. Each request transcribes one complete utterance. `--stt-capacity` limits the total number of running and queued transcriptions. Excess requests receive HTTP 429.

```bash
ffmpeg -i recording.wav -ac 1 -ar 16000 -f s16le recording.pcm
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -H 'Content-Type: application/octet-stream' \
  --data-binary @recording.pcm
```

The transcription endpoint accepts up to 15 seconds of raw mono, 16 kHz, signed 16-bit little-endian PCM. It returns a JSON object containing `text`. The `/metrics` endpoint reports latency for successful transcriptions. Both models use the visible NVIDIA GPU. faster-whisper also requires CUDA and cuDNN libraries accessible to CTranslate2. Measure capacity on the deployment hardware. [Faster-whisper GPU requirements](https://github.com/SYSTRAN/faster-whisper#gpu)

## Experimental inference modules

The `mini-tts serve` command uses the Piper and optional faster-whisper runners described above. The repository also contains standalone experiments for request lifecycle, continuous text generation, KV block allocation, paged attention, audio scheduling, batching, and metrics. These experiments are outside the served speech path. The text-generation prototype requires PyTorch, Transformers, and CUDA separately. Its GPU execution and performance have yet to be validated.
