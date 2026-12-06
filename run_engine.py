import argparse
import asyncio
from contextlib import suppress

from engine.engine import ContinuousBatchEngine


async def run(args: argparse.Namespace) -> None:
    engine = ContinuousBatchEngine(
        model_id=args.model_id,
        max_batch_size=args.max_batch_size,
        num_blocks=args.num_cache_blocks,
        block_size=args.block_size,
    )
    worker = asyncio.create_task(engine.run())

    try:
        answer = await engine.generate(
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        print(answer)
    finally:
        worker.cancel()
        with suppress(asyncio.CancelledError):
            await worker


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate text with the vlllm experimental inference engine."
    )
    parser.add_argument(
        "--model-id",
        default="HuggingFaceTB/SmolLM2-135M-Instruct",
        help="Hugging Face causal language model ID",
    )
    parser.add_argument("--prompt", required=True, help="Text prompt to complete")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-batch-size", type=int, default=4)
    parser.add_argument("--num-cache-blocks", type=int, default=1024)
    parser.add_argument("--block-size", type=int, default=16)
    args = parser.parse_args()

    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.max_batch_size < 1 or args.num_cache_blocks < 1 or args.block_size < 1:
        parser.error("Batch size and cache dimensions must be positive")
    if args.temperature < 0:
        parser.error("--temperature cannot be negative")
    if not 0 < args.top_p <= 1:
        parser.error("--top-p must be greater than 0 and at most 1")

    asyncio.run(run(args))


if __name__ == "__main__":
    main()
