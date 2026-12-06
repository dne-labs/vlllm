# vlllm

An educational, custom LLM inference engine prototype in Python and PyTorch. It explores request scheduling, batched autoregressive decoding, per-request KV-cache blocks, paged attention, and token sampling.

This repository focuses on the inference engine itself. It does not include a TTS/ASR system, frontend, or HTTP application server. It is a learning prototype, not a production-ready or vLLM-equivalent runtime.

## Current engine flow

1. A prompt is tokenized and wrapped in an `InferenceRequest`.
2. The scheduler queues requests and admits up to `max_batch_size`, subject to available KV-cache blocks.
3. The model runner prefills newly admitted prompts and samples their first token.
4. On each decode round, the runner processes active requests together, samples one next token per request, and publishes tokens to each request's stream.
5. When a request finishes or fails, the runner state and its KV-cache block allocation are released.

## Core modules

| File | Responsibility |
| --- | --- |
| `engine/request.py` | Request state, token history, sampling settings, and timing |
| `engine/scheduler.py` | FIFO admission, active-batch limit, and request cache allocation |
| `engine/model_runner.py` | Hugging Face causal-LM loading, prompt prefill, batched decode, and per-request state |
| `engine/block_manager.py` | GPU key/value cache tensors, physical block allocation, and request block tables |
| `engine/paged_attention.py` | Llama-style attention adapter that writes and reads the paged cache |
| `engine/sampler.py` | Greedy, temperature, and top-p token selection |
| `engine/engine.py` | Connects incoming requests, scheduler, model runner, and token streams |
| `run_engine.py` | Small command-line entry point for one prompt |

## Setup

Use a Python version supported by the installed PyTorch and Transformers packages. Install a CUDA-enabled PyTorch build that matches the NVIDIA driver and CUDA environment on your machine. Then install the project:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch transformers
python -m pip install -e . --no-deps
```

Check that PyTorch can see the GPU before running the engine:

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA GPU')"
```

The default model is `HuggingFaceTB/SmolLM2-135M-Instruct`. The first run downloads model files from Hugging Face.

## Run

```bash
vlllm --prompt "Explain GPU inference in simple words." --max-new-tokens 80
```

Or:

```bash
python run_engine.py --prompt "Explain GPU inference in simple words." --max-new-tokens 80
```

Useful options:

```text
--model-id              Hugging Face causal-LM model ID
--max-new-tokens        Maximum generated tokens
--temperature           0 means greedy decoding
--top-p                 Nucleus sampling threshold
--max-batch-size        Maximum active requests in one decode batch
--num-cache-blocks      Number of fixed-size KV-cache blocks
--block-size            Tokens stored in each cache block
```

## What this prototype currently demonstrates

- Model weights are loaded once when the engine starts.
- Requests have explicit waiting, running, finished, and failed states.
- The scheduler limits active requests and accounts for cache capacity.
- KV tensors are stored in fixed-size physical blocks, with a per-request block table mapping logical token positions to physical blocks.
- Prefill is performed for newly admitted requests; active requests then advance one token per decode round.
- Sampling supports greedy decoding, temperature, and top-p.

## Limitations and next engineering work

- The engine requires CUDA. GPU correctness, stability, and performance still need to be validated on the target hardware.
- The model adapter currently assumes a Llama-style Hugging Face causal language model. It is not a general adapter for every architecture.
- The paged-attention implementation is a reference PyTorch path: it gathers each request's paged keys and values into sequence order and calls PyTorch scaled-dot-product attention per request. It is not a fused CUDA/Triton attention kernel and should not be described as vLLM's optimized PagedAttention.
- Prefill is currently done request by request. Decode is batched, but scheduling, padding, memory behavior, and failure paths need validation before making throughput claims.
- There is no HTTP server, TTS, ASR, quantization, multi-GPU execution, or automatic scaling in this repository scope.
- Do not claim a user-per-GPU capacity until it has been measured with the selected model, GPU, prompt lengths, and latency target.

## Scope

The goal is to improve this LLM engine step by step: validate the current single-GPU path, make request/cache cleanup robust, add LLM-specific metrics and benchmarks, and optimize the measured bottlenecks. Add features only when they fit the selected model architecture and can be verified.
