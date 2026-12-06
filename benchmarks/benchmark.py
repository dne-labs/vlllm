"""Measure a running server with concurrent PCM requests."""
import argparse
import json
import math
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from statistics import mean
from time import perf_counter
from urllib.request import Request, urlopen


def synthesize(url, payload, timeout):
    started = perf_counter()
    first_audio = None
    last_chunk = None
    gaps = []
    audio_bytes = 0
    request = Request(url, data=payload, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        rate = int(response.headers["X-Audio-Sample-Rate"])
        while chunk := response.read1(65536):
            now = perf_counter()
            if first_audio is None:
                first_audio = now - started
            else:
                gaps.append(now - last_chunk)
            last_chunk = now
            audio_bytes += len(chunk)
    if not audio_bytes:
        raise ValueError("Empty audio response")
    latency = perf_counter() - started
    duration = audio_bytes / (2 * rate)
    return latency, first_audio, gaps, duration


def sample_gpu(stop, samples, gpu):
    while not stop.is_set():
        try:
            result = subprocess.run(
                ["nvidia-smi", "-i", gpu, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                check=True, capture_output=True, text=True, timeout=3,
            )
            samples.append(int(result.stdout.strip()))
        except (OSError, ValueError, subprocess.SubprocessError):
            return
        stop.wait(0.2)


def percentiles(values):
    if not values:
        return None
    ordered = sorted(values)
    return {
        f"p{percent}": round(ordered[math.ceil(len(ordered) * percent / 100) - 1], 4)
        for percent in (50, 95)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="en_US-lessac-medium")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--requests", type=int, default=20, help="Requests at each concurrency")
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--gpu", default="0", help="Local nvidia-smi GPU index or UUID")
    args = parser.parse_args()
    if min(args.requests, *args.concurrency, args.timeout) <= 0:
        parser.error("Request count, concurrency and timeout must be positive")

    payload = json.dumps({
        "model": args.model,
        "input": "Hello there. This is a concurrent speech benchmark. Each sentence produces speech.",
        "response_format": "pcm",
    }).encode()
    url = args.url.rstrip("/") + "/v1/audio/speech"
    for concurrency in args.concurrency:
        stop = threading.Event()
        memory = []
        sampler = threading.Thread(target=sample_gpu, args=(stop, memory, args.gpu))
        if shutil.which("nvidia-smi"):
            sampler.start()
        successes = []
        failures = {}
        started = perf_counter()
        try:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = [pool.submit(synthesize, url, payload, args.timeout) for _ in range(args.requests)]
                for future in futures:
                    try:
                        successes.append(future.result())
                    except Exception as exc:
                        reason = str(exc)
                        failures[reason] = failures.get(reason, 0) + 1
            elapsed = perf_counter() - started
        finally:
            stop.set()
            if sampler.ident is not None:
                sampler.join()
        print(json.dumps({
            "concurrency": concurrency,
            "completed": len(successes),
            "failures": failures,
            "latency_seconds": percentiles([row[0] for row in successes]),
            "first_audio_seconds": percentiles([row[1] for row in successes]),
            "transport_chunk_gap_seconds": percentiles([gap for row in successes for gap in row[2]]),
            "mean_end_to_end_rtf": round(mean(row[0] / row[3] for row in successes), 4) if successes else None,
            "requests_per_second": round(len(successes) / elapsed, 4),
            "audio_seconds_per_second": round(sum(row[3] for row in successes) / elapsed, 4),
            "sampled_gpu_memory_peak_mib": max(memory, default=None),
        }))


if __name__ == "__main__":
    main()
