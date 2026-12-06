# vlllm

**A memory-aware LLM inference engine for autoregressive text generation.**

vlllm is a custom PyTorch runtime focused on the core work behind LLM inference: managing generation requests, scheduling prefill and decode, storing per-request KV state in fixed-size GPU blocks, and sampling output tokens.

The goal is to make concurrent generation more memory-efficient and measurable, then improve throughput and latency through verified runtime optimizations.

> **Project status:** Active development. The current implementation is a single-GPU prototype; its correctness and performance have not yet been validated on target GPU hardware. This repository focuses on the inference engine and does not include TTS, ASR, a frontend, or an application server.

## Project page

A static introduction to the engine lives in `site/`. Preview it locally with:

```bash
python -m http.server 4173 --directory site
```

Then open `http://localhost:4173`.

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
| `run_engine.py` | Command-line entry point for text generation |

## Current implementation

- Loads a Hugging Face causal language model once and keeps its weights resident during generation.
- Uses a FIFO request queue and a configurable maximum decode batch size.
- Prefills newly admitted prompts individually and decodes active requests in batched steps.
- Allocates per-request KV cache from fixed-size GPU blocks and tracks each request's logical-to-physical block table.
- Supports greedy sampling, temperature, and top-p.
- Defaults to `HuggingFaceTB/SmolLM2-135M-Instruct` and currently expects a Llama-style model structure.

### Attention implementation

The current paged-attention path is a correctness-oriented PyTorch implementation. It writes keys and values into physical cache pages, gathers the requested sequence back into contiguous tensors, and calls PyTorch scaled-dot-product attention for each request. This demonstrates the page-table and cache-management flow, but it is not a fused CUDA/Triton kernel and should not be expected to match the performance of a production inference runtime.

## Requirements

- Python 3.11 or later, compatible with the selected PyTorch release
- An NVIDIA GPU and a CUDA-enabled PyTorch build
- A model architecture compatible with the current Llama-style adapter
- Hugging Face access for downloading the selected model on first run

Install a PyTorch build compatible with your driver and CUDA environment, then install the engine:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch transformers
python -m pip install -e . --no-deps
```

Confirm CUDA is available:

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

## Run

```bash
vlllm --prompt "Explain GPU inference in simple words." --max-new-tokens 80
```

Equivalent direct invocation:

```bash
python run_engine.py --prompt "Explain GPU inference in simple words." --max-new-tokens 80
```

Options include:

| Option | Purpose |
| --- | --- |
| `--model-id` | Hugging Face causal language model ID |
| `--max-new-tokens` | Maximum number of generated tokens |
| `--temperature` | Sampling temperature; zero selects greedy decoding |
| `--top-p` | Nucleus sampling threshold |
| `--max-batch-size` | Maximum active requests in a decode batch |
| `--num-cache-blocks` | Number of KV cache blocks |
| `--block-size` | Token positions per cache block |

The first run downloads the model. GPU compatibility, model compatibility, and cache sizing depend on the selected hardware and model configuration.

## Production-readiness plan

The engine should earn production claims through correctness and performance evidence. The next engineering milestones are:

1. **Correctness:** compare generated tokens and logits with the unmodified Hugging Face model; cover prompt prefill, decode, EOS, sampling, and multiple concurrent requests.
2. **Resource safety:** make cache allocation/release, request cancellation, failure handling, context limits, and cache-exhaustion behavior explicit and reliable.
3. **Model support:** define a model-adapter contract and maintain a tested compatibility matrix instead of assuming every causal model has the same internal structure.
4. **GPU performance:** replace the gather-and-attend reference path with a fused paged-attention kernel; measure prefill and decode separately.
5. **Scheduling:** improve admission, fairness, prefill/decode coordination, and continuous batching based on measured queueing and GPU utilization.
6. **Observability:** expose engine-level counters and histograms for active/waiting requests, cache use, queue time, time to first token, inter-token latency, failures, and preemptions.
7. **Benchmarking:** publish reproducible results for a named GPU, model, precision, context/output lengths, concurrency, p50/p95 latency, throughput, and peak memory.
8. **Memory and scale optimizations:** evaluate weight/KV quantization, cache offload, and multi-GPU execution only after correctness and baseline measurements.

No per-GPU user capacity or throughput result is claimed yet. Those numbers must come from reproducible benchmarks on the target model and hardware.

## Scope

vlllm is focused on the LLM inference runtime: request lifecycle, scheduling, model execution, KV-cache management, attention, sampling, and engine-level measurement. Application interfaces can be added separately without becoming part of the runtime core.
