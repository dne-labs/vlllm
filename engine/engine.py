import asyncio
from uuid import uuid4

from engine.block_manager import BlockManager
from engine.model_runner import ModelRunner
from engine.request import InferenceRequest, RequestStatus
from engine.scheduler import Scheduler


class ContinuousBatchEngine:
    def __init__(
        self,
        model_id: str = "HuggingFaceTB/SmolLM2-135M-Instruct",
        max_batch_size: int = 4,
        num_blocks: int = 1024,
        block_size: int = 16,
    ):
        # Load the model first so the cache can use its dimensions.
        self.model_runner = ModelRunner(model_id=model_id)

        self.block_manager = BlockManager.from_model(
            self.model_runner.model,
            num_blocks=num_blocks,
            block_size=block_size,
        )
        self.model_runner.attach_paged_cache(self.block_manager)

        self.scheduler = Scheduler(
            block_manager=self.block_manager,
            max_batch_size=max_batch_size,
        )

        self.incoming: asyncio.Queue[InferenceRequest] = asyncio.Queue()
        self.streams: dict[str, asyncio.Queue] = {}

    async def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ):
        """Queue a prompt and yield generated token IDs as they arrive."""
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")

        request = InferenceRequest(
            request_id=uuid4().hex,
            prompt=prompt,
            prompt_token_ids=self.model_runner.tokenize_prompt(prompt),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )

        token_queue: asyncio.Queue = asyncio.Queue()
        self.streams[request.request_id] = token_queue
        await self.incoming.put(request)

        try:
            while True:
                event, value = await token_queue.get()

                if event == "token":
                    yield value
                elif event == "done":
                    return
                elif event == "error":
                    raise RuntimeError(value)
        finally:
            self.streams.pop(request.request_id, None)

    async def generate(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> str:
        """Wait for all tokens and return the completed answer."""
        token_ids = []

        async for token_id in self.generate_stream(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        ):
            token_ids.append(token_id)

        return self.model_runner.tokenizer.decode(
            token_ids,
            skip_special_tokens=True,
        )

    def _admit_incoming(self) -> None:
        """Move new requests into the scheduler's waiting queue."""
        while not self.incoming.empty():
            request = self.incoming.get_nowait()
            self.scheduler.add_request(request)

    def _publish_token(self, request_id: str, token_id: int) -> None:
        """Send one generated token to that request's waiting client."""
        queue = self.streams.get(request_id)
        if queue is not None:
            queue.put_nowait(("token", token_id))

    def _complete(self, request: InferenceRequest) -> None:
        """Release the request's cache and notify its client."""
        self.model_runner.release(request.request_id)
        self.scheduler.mark_finished(request.request_id)

        queue = self.streams.get(request.request_id)
        if queue is None:
            return

        if request.status == RequestStatus.FINISHED:
            queue.put_nowait(("done", None))
        else:
            queue.put_nowait(
                ("error", request.error or "Request failed")
            )

    async def run(self) -> None:
        """Continuously admit requests and decode active requests in batches."""
        while True:
            self._admit_incoming()

            newly_admitted = self.scheduler.schedule()

            # Prefill each newly admitted prompt.
            for request in newly_admitted:
                try:
                    token_id = self.model_runner.prefill(request)
                    self._publish_token(request.request_id, token_id)
                except Exception as exc:
                    request.fail(str(exc))
                    self._complete(request)
                    continue

                if request.status in (
                    RequestStatus.FINISHED,
                    RequestStatus.FAILED,
                ):
                    self._complete(request)

            # Reserve more logical blocks when generated tokens need them.
            for request in list(self.scheduler.running.values()):
                if request.status != RequestStatus.RUNNING:
                    continue

                tokens_needed = (
                    len(request.prompt_token_ids)
                    + request.num_generated_tokens
                )

                try:
                    self.block_manager.ensure_capacity(
                        request,
                        tokens_needed,
                    )
                except Exception as exc:
                    request.fail(str(exc))
                    self._complete(request)

            active = [
                request
                for request in self.scheduler.running.values()
                if request.status == RequestStatus.RUNNING
            ]

            if active:
                try:
                    token_ids = self.model_runner.decode_batch(active)
                except Exception as exc:
                    for request in active:
                        if request.status == RequestStatus.RUNNING:
                            request.fail(str(exc))
                            self._complete(request)
                else:
                    for request in active:
                        token_id = token_ids[request.request_id]
                        self._publish_token(request.request_id, token_id)

                        if request.status in (
                            RequestStatus.FINISHED,
                            RequestStatus.FAILED,
                        ):
                            self._complete(request)

            # Let other requests enter the queue between decode rounds.
            if newly_admitted or active:
                await asyncio.sleep(0)
            else:
                await asyncio.sleep(0.01)