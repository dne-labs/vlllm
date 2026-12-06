# engine/scheduler.py

from collections import deque
from math import ceil

from engine.block_manager import BlockManager
from engine.request import InferenceRequest, RequestStatus


class Scheduler:
    def __init__(
        self,
        block_manager: BlockManager,
        max_batch_size: int = 4,
    ):
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be at least 1")

        self.block_manager = block_manager
        self.max_batch_size = max_batch_size
        self.waiting: deque[InferenceRequest] = deque()
        self.running: dict[str, InferenceRequest] = {}

    def add_request(self, request: InferenceRequest) -> None:
        """Add a new request to the end of the waiting queue."""
        if request.status != RequestStatus.WAITING:
            raise ValueError("Only waiting requests can be scheduled")
        if request.request_id in self.running:
            raise ValueError(f"Request {request.request_id!r} is already running")

        self.waiting.append(request)

    # def schedule(self) -> list[InferenceRequest]:
    #     """Start a FIFO batch, reserving prompt cache blocks first."""
    #     batch = []

    #     while self.waiting and len(batch) < self.max_batch_size:
    #         request = self.waiting[0]
    #         prompt_tokens = len(request.prompt_token_ids)
    #         required_blocks = ceil(
    #             prompt_tokens / self.block_manager.block_size
    #         )

    #         # Keep FIFO order: wait for the first request to fit.
    #         if required_blocks > self.block_manager.free_count:
    #             break

    #         self.block_manager.allocate(request, prompt_tokens)
    #         request.start()
    #         self.waiting.popleft()

    #         self.running[request.request_id] = request
    #         batch.append(request)

    #     return batch
    
    def schedule(self) ->  list[InferenceRequest]:
        """Strat waiting request without excedding the active bathcing limit"""
        available_slots = self.max_batch_size - len(self.running)
        if available_slots <= 0:
            return []
        

        batch = []

        while self.waiting and len(batch) < available_slots:
            request = self.waiting[0]
            prompt_tokens = len(request.prompt_token_ids)
            required_blocks = ceil(
                prompt_tokens / self.block_manager.block_size
            )


            if required_blocks > self.block_manager.free_count:
                break

            self.block_manager.allocate(request, prompt_tokens)
            request.start()
            self.waiting.popleft()


            self.running[request.request_id] = request
            batch.append(request)

        return batch

    def mark_finished(self, request_id: str) -> None:
        """Release cache blocks after the request has finished or failed."""
        if request_id not in self.running:
            raise KeyError(f"Request {request_id!r} is not running")

        request = self.running[request_id]
        if request.status not in (RequestStatus.FINISHED, RequestStatus.FAILED):
            raise ValueError("Request must be finished or failed first")

        self.block_manager.release(request)
        del self.running[request_id]

    def waiting_count(self) -> int:
        return len(self.waiting)

    def running_count(self) -> int:
        return len(self.running)