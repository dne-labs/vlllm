from dataclasses import dataclass, field
from enum import Enum
from time import monotonic
from typing import Optional


class RequestStatus(str, Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"
    FAILED = "failed"

@dataclass
class InferenceRequest:
    """
    State for one generation request.
    prompt_token_ids contains the prompt after tokenization.
    generated_token_ids stores tokens produced by the model.
    """

    request_id: str
    prompt : str
    prompt_token_ids : list[int]
    max_new_tokens: int = 128
    temperature: float = 0.0
    top_p : float = 1.0

    generated_token_ids: list[int] = field(default_factory=list)
    status: RequestStatus = RequestStatus.WAITING
    error: Optional[str]= None


    block_table : list[int] = field(default_factory=list)


    create_at : float = field(default_factory=monotonic)
    started_at : Optional[float] = None
    finished_at: Optional[float] = None

    def start(self) -> None:
        """Mark the request as active running"""
        if self.status != RequestStatus.WAITING:
            raise ValueError(f"Cannot start a request in status {self.status}")

        self.status = RequestStatus.RUNNING
        self.started_at = monotonic()

    def add_token(self, token_id : int) -> None:
        """Record one generated token"""
        if self.status != RequestStatus.RUNNING:
            raise ValueError("Can only add tokens to a running request")
        
        self.generated_token_ids.append(token_id)

        if len(self.generated_token_ids) >= self.max_new_tokens:
            self.finish()
        
    def finish(self) -> None:
        """Mark the request as complete"""
        if self.status not in (RequestStatus.RUNNING, RequestStatus.WAITING):
            raise ValueError(f"Connot finish a request in status {self.status}")

        self.status = RequestStatus.FINISHED
        self.finished_at = monotonic()

    def fail(self, reason: str) -> None:
        """Mark the request as fialed and store the reason"""
        if self.status in (RequestStatus.FINISHED, RequestStatus.FAILED):
            raise ValueError(f"Cannot fail a request in status {self.status}")

        self.status = RequestStatus.FAILED
        self.error = reason
        self.finished_at = monotonic()

    @property
    def num_generated_tokens(self) -> int:
        return len(self.generated_token_ids)

    @property
    def queue_time_seconds(self) -> Optional[float]:
        """Time between creation and the start generation"""
        if self.started_at is None:
            return None
        return self.started_at - self.create_at

    @property
    def total_time_seconds(self) -> Optional[float]:
        """time between creattion and completion"""
        if self.finished_at is None:
            return None
        return self.finished_at - self.create_at
