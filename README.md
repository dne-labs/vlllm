# vlllm

**A memory-aware LLM inference engine for autoregressive text generation.**

vlllm is a custom PyTorch runtime focused on the core work behind LLM inference: managing generation requests, scheduling prefill and decode, storing per-request KV state in fixed-size GPU blocks, and sampling output tokens.

The goal is to make concurrent generation more memory-efficient and measurable, then improve throughput and latency through verified runtime optimizations.

> **Project status:** Active development. The current implementation is a single-GPU prototype; its correctness and performance have not yet been validated on target GPU hardware. This repository focuses on the inference engine and does not include TTS, ASR, or an inference application server.

## Project page

The Next.js landing page is in `site/` and uses the App Router with Tailwind CSS.

```bash
cd site
npm install
npm run dev
```

Open `http://localhost:3000` to view the page. Use `npm run build` to create a production build.

## Runtime overview

For each prompt, the engine tokenizes the input and creates an inference request. The scheduler admits requests while respecting the active batch limit and available cache blocks. The model runner prefills prompts, then decodes one token per active request in shared model calls. Generated tokens are routed to each request's stream. When a request finishes or fails, its model state and cache allocation are released.

## Components

| Component | Responsibility |
| --- | --- |
| `engine/request.py` | Request state, token history, sampling settings, and timing |
| `engine/scheduler.py` | FIFO admission, active batch limits, and cache allocation |
| `engine/model_runner.py` | Hugging Face model loading, prompt prefill, batched decode, and request state |
| `engine/block_manager.py` | GPU key/value tensors, physical cache blocks, and per-request block tables |
| `engine/paged_attention.py` | Llama-style attention adapter that reads and writes paged KV state |
| `engine/sampler.py` | Greedy decoding, temperature sampling, and top-p sampling |
| `engine/engine.py` | Connects incoming requests, scheduling, model execution, and token streams |

## Current implementation

- Loads a Hugging Face causal language model once and keeps its weights resident during generation.
- Uses a FIFO request queue and a configurable maximum decode batch size.
- Prefills newly admitted prompts individually and decodes active requests in batched steps.
- Allocates per-request KV cache from fixed-size GPU blocks and tracks each request's logical-to-physical block table.
- Supports greedy sampling, temperature, and top-p.
- Defaults to `HuggingFaceTB/SmolLM2-135M-Instruct` and currently expects a Llama-style model structure.

### Attention implementation

The current paged-attention path is a correctness-oriented PyTorch implementation. It writes keys and values into physical cache pages, gathers the requested sequence back into contiguous tensors, and calls PyTorch scaled-dot-product attention for each request. This is not a fused CUDA/Triton kernel.

## Inference engine setup

Use Python 3.11 or later, a CUDA-enabled PyTorch build compatible with your NVIDIA driver, and Hugging Face access to download the default model.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch transformers
python -m pip install -e . --no-deps
```

Check that PyTorch can see the GPU:

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

Run generation:

```bash
vlllm --prompt "Explain GPU inference in simple words." --max-new-tokens 80
```

## Production-readiness plan

The next engineering milestones are:

1. **Correctness:** compare generated tokens and logits with the original model; cover prefill, decode, EOS, sampling, and concurrent requests.
2. **Resource safety:** make cache allocation and release, cancellation, failure handling, context limits, and cache exhaustion behavior reliable.
3. **Model support:** define a model-adapter contract and a tested compatibility matrix.
4. **GPU performance:** replace the gather-and-attend reference path with fused paged attention; measure prefill and decode separately.
5. **Scheduling:** improve admission, fairness, prefill/decode coordination, and continuous batching based on measurements.
6. **Observability:** expose engine metrics for active/waiting requests, cache use, queue time, time to first token, inter-token latency, failures, and preemptions.
7. **Benchmarking:** publish reproducible results for named hardware, model, precision, prompt/output lengths, concurrency, latency percentiles, throughput, and peak memory.
8. **Memory and scale:** evaluate weight/KV quantization, cache offload, and multi-GPU execution after correctness and baseline measurements.

No per-GPU capacity or throughput number is claimed until it has been measured on the target model and hardware.

## Scope

vlllm focuses on the LLM inference runtime: request lifecycle, scheduling, model execution, KV-cache management, attention, sampling, and engine-level measurement. The Next.js project page is a separate introduction to the engine.
