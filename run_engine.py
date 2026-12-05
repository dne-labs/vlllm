import asyncio

from engine.engine import ContinuousBatchEngine


async def main():
    engine = ContinuousBatchEngine(max_batch_size=4)
    worker = asyncio.create_task(engine.run())

    try:
        answers = await asyncio.gather(
            engine.generate("Explain GPU inference simply.", max_new_tokens=40),
            engine.generate("What does a KV cache do?", max_new_tokens=40),
            engine.generate("What is batching?", max_new_tokens=40),
        )

        for answer in answers:
            print(answer)
            print("---")
    finally:
        worker.cancel()
        try:
            await worker
        except asyncio.CancelledError:
            pass


asyncio.run(main())