# engine/block_manager.py

from collections import deque
from math import ceil

import torch

from engine.request import InferenceRequest


class BlockManager:
    """
    Allocates fixed-size KV-cache blocks and stores their tensors on the GPU.

    Cache layout:
        [model layer, physical block, token within block, KV head, head dimension]
    """

    def __init__(
        self,
        *,
        num_blocks: int,
        block_size: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float16,
    ):
        if num_blocks < 1:
            raise ValueError("num_blocks must be at least 1")
        if block_size < 1:
            raise ValueError("block_size must be at least 1")
        if num_layers < 1 or num_kv_heads < 1 or head_dim < 1:
            raise ValueError("Model cache dimensions must be positive")
        if not torch.cuda.is_available() and str(device).startswith("cuda"):
            raise RuntimeError("CUDA GPU not found")

        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.device = torch.device(device)
        self.dtype = dtype

        # These are the actual key and value tensors on the selected device.
        cache_shape = (
            num_layers,
            num_blocks,
            block_size,
            num_kv_heads,
            head_dim,
        )
        self.key_cache = torch.empty(
            cache_shape,
            device=self.device,
            dtype=dtype,
        )
        self.value_cache = torch.empty(
            cache_shape,
            device=self.device,
            dtype=dtype,
        )

        self.free_blocks = deque(range(num_blocks))
        self.allocations: dict[str, list[int]] = {}

    @classmethod
    def from_model(
        cls,
        model,
        *,
        num_blocks: int,
        block_size: int,
        device: str | torch.device = "cuda",
    ) -> "BlockManager":
        """Create cache storage using the model's attention dimensions."""
        config = model.config

        num_layers = config.num_hidden_layers
        num_attention_heads = config.num_attention_heads
        num_kv_heads = getattr(
            config,
            "num_key_value_heads",
            num_attention_heads,
        )
        head_dim = getattr(
            config,
            "head_dim",
            config.hidden_size // num_attention_heads,
        )

        return cls(
            num_blocks=num_blocks,
            block_size=block_size,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            device=device,
            dtype=next(model.parameters()).dtype,
        )

    def _blocks_needed(self, token_count: int) -> int:
        if token_count < 0:
            raise ValueError("token_count cannot be negative")
        if token_count == 0:
            return 0
        return ceil(token_count / self.block_size)

    def allocate(self, request: InferenceRequest, token_count: int) -> None:
        """Reserve enough physical blocks for a request's token positions."""
        request_id = request.request_id

        if request_id in self.allocations:
            raise ValueError(f"Request {request_id!r} already has blocks")

        blocks_needed = self._blocks_needed(token_count)
        if blocks_needed > self.free_count:
            raise RuntimeError("Not enough free KV-cache blocks")

        blocks = [
            self.free_blocks.popleft()
            for _ in range(blocks_needed)
        ]

        self.allocations[request_id] = blocks
        request.block_table = blocks.copy()

    def ensure_capacity(
        self,
        request: InferenceRequest,
        token_count: int,
    ) -> None:
        """Allocate more blocks if generation grows beyond current capacity."""
        request_id = request.request_id

        if request_id not in self.allocations:
            raise KeyError(f"Request {request_id!r} has no allocated blocks")

        required = self._blocks_needed(token_count)
        current = self.allocations[request_id]
        additional = required - len(current)

        if additional <= 0:
            return
        if additional > self.free_count:
            raise RuntimeError("Not enough free KV-cache blocks")

        new_blocks = [
            self.free_blocks.popleft()
            for _ in range(additional)
        ]

        current.extend(new_blocks)
        request.block_table = current.copy()

    def write(
        self,
        request: InferenceRequest,
        layer_idx: int,
        start_pos: int,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        """
        Write one layer's KV tensors into the request's pages.

        keys and values must have shape:
            [num_kv_heads, number_of_tokens, head_dim]
        """
        if request.request_id not in self.allocations:
            raise KeyError(f"Request {request.request_id!r} has no allocated blocks")
        if not 0 <= layer_idx < self.num_layers:
            raise IndexError("layer_idx is outside the model")
        if start_pos < 0:
            raise ValueError("start_pos cannot be negative")
        if keys.shape != values.shape or keys.ndim != 3:
            raise ValueError(
                "keys and values must have matching "
                "[KV heads, tokens, head dimension] shapes"
            )
        if keys.shape[0] != self.num_kv_heads:
            raise ValueError("KV-head count does not match cache configuration")
        if keys.shape[2] != self.head_dim:
            raise ValueError("head dimension does not match cache configuration")
        if keys.device != self.device or values.device != self.device:
            raise ValueError("KV tensors must be on the cache device")

        token_count = keys.shape[1]
        end_pos = start_pos + token_count
        self.ensure_capacity(request, end_pos)

        positions = torch.arange(
            start_pos,
            end_pos,
            dtype=torch.long,
            device=self.device,
        )
        logical_blocks = positions // self.block_size
        offsets = positions % self.block_size

        block_table = torch.tensor(
            request.block_table,
            dtype=torch.long,
            device=self.device,
        )
        physical_blocks = block_table[logical_blocks]

        # Convert [heads, tokens, head_dim] to [tokens, heads, head_dim].
        self.key_cache[layer_idx, physical_blocks, offsets] = keys.permute(1, 0, 2)
        self.value_cache[layer_idx, physical_blocks, offsets] = values.permute(1, 0, 2)

    def read(
        self,
        request: InferenceRequest,
        layer_idx: int,
        token_count: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Gather a request's cached tokens in sequence order.

        Returns keys and values shaped:
            [num_kv_heads, token_count, head_dim]
        """
        if request.request_id not in self.allocations:
            raise KeyError(f"Request {request.request_id!r} has no allocated blocks")
        if not 0 <= layer_idx < self.num_layers:
            raise IndexError("layer_idx is outside the model")
        if token_count < 0:
            raise ValueError("token_count cannot be negative")

        required = self._blocks_needed(token_count)
        if required > len(request.block_table):
            raise ValueError("Request has not allocated enough blocks")

        positions = torch.arange(
            token_count,
            dtype=torch.long,
            device=self.device,
        )
        logical_blocks = positions // self.block_size
        offsets = positions % self.block_size

        block_table = torch.tensor(
            request.block_table,
            dtype=torch.long,
            device=self.device,
        )
        physical_blocks = block_table[logical_blocks]

        # Indexed output is [tokens, KV heads, head_dim].
        keys = self.key_cache[layer_idx, physical_blocks, offsets]
        values = self.value_cache[layer_idx, physical_blocks, offsets]

        # Return [KV heads, tokens, head_dim].
        return keys.permute(1, 0, 2), values.permute(1, 0, 2)

    def release(self, request: InferenceRequest) -> None:
        """Return the request's physical blocks to the free pool."""
        request_id = request.request_id

        if request_id not in self.allocations:
            raise KeyError(f"Request {request_id!r} has no allocated blocks")

        blocks = self.allocations.pop(request_id)
        self.free_blocks.extend(blocks)
        request.block_table.clear()

    @property
    def free_count(self) -> int:
        return len(self.free_blocks)

    @property
    def used_count(self) -> int:
        return sum(len(blocks) for blocks in self.allocations.values())

    @property
    def allocated_bytes(self) -> int:
        """Bytes reserved by the key and value tensors."""
        elements = (
            self.num_layers
            * self.num_blocks
            * self.block_size
            * self.num_kv_heads
            * self.head_dim
            * 2  # keys and values
        )
        return elements * torch.empty((), dtype=self.dtype).element_size()