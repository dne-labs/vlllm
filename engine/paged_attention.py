# engine/paged_attention.py

import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.request import InferenceRequest
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb


def paged_attention(
    query: torch.Tensor,
    new_keys: torch.Tensor,
    new_values: torch.Tensor,
    *,
    cache,
    request: InferenceRequest,
    layer_idx: int,
    start_pos: int,
    num_key_value_groups: int,
) -> torch.Tensor:
    """
    Attention for one request and one model layer.

    Shapes:
      query:     [query_heads, query_tokens, head_dim]
      new_keys:  [kv_heads, query_tokens, head_dim]
      new_values:[kv_heads, query_tokens, head_dim]

    The cache stores K/V in physical pages; request.block_table maps
    sequence positions to those pages.
    """
    query_tokens = query.shape[1]

    # Store the K/V produced by this model step in the request's pages.
    cache.write(
        request,
        layer_idx,
        start_pos,
        new_keys,
        new_values,
    )

    total_tokens = start_pos + query_tokens

    # Read the request's paged history back in sequence order.
    keys, values = cache.read(
        request,
        layer_idx,
        total_tokens,
    )

    # Expand grouped-query KV heads to match the query-head count.
    if num_key_value_groups > 1:
        keys = keys.repeat_interleave(num_key_value_groups, dim=0)
        values = values.repeat_interleave(num_key_value_groups, dim=0)

    # Add a batch dimension for PyTorch scaled_dot_product_attention.
    query = query.unsqueeze(0)
    keys = keys.unsqueeze(0)
    values = values.unsqueeze(0)

    # For prefill, query token i can attend to the prompt up to its own
    # position. For decode with one query token, it can attend to all history.
    query_positions = start_pos + torch.arange(
        query_tokens,
        device=query.device,
    )
    key_positions = torch.arange(
        total_tokens,
        device=query.device,
    )
    allowed = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
    allowed = allowed.unsqueeze(0).unsqueeze(0)  # [1, 1, Q, K]

    output = F.scaled_dot_product_attention(
        query,
        keys,
        values,
        attn_mask=allowed,
        dropout_p=0.0,
    )

    return output.squeeze(0)  # [query_heads, query_tokens, head_dim]


class PagedLlamaAttention(nn.Module):
    """
    Llama attention adapter that writes and reads K/V through BlockManager.
    """

    def __init__(self, original_attention: nn.Module):
        super().__init__()

        # Reuse the pretrained attention projection weights.
        self.q_proj = original_attention.q_proj
        self.k_proj = original_attention.k_proj
        self.v_proj = original_attention.v_proj
        self.o_proj = original_attention.o_proj

        config = original_attention.config
        self.layer_idx = original_attention.layer_idx
        self.head_dim = original_attention.head_dim
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = (
            self.num_heads // self.num_key_value_heads
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        cache=None,
        paged_cache=None,
        requests: list[InferenceRequest] | None = None,
        start_positions: list[int] | None = None,
        **kwargs,
    ):
        if paged_cache is None or requests is None or start_positions is None:
            raise ValueError(
                "Paged attention requires paged_cache, requests, "
                "and start_positions"
            )
        if position_embeddings is None:
            raise ValueError("Llama position embeddings were not provided")
        if len(requests) != hidden_states.shape[0]:
            raise ValueError("One request is required for each batch row")
        if len(start_positions) != len(requests):
            raise ValueError("One start position is required per request")

        batch_size, query_tokens, _ = hidden_states.shape

        query = self.q_proj(hidden_states)
        query = query.view(
            batch_size,
            query_tokens,
            self.num_heads,
            self.head_dim,
        ).transpose(1, 2)

        keys = self.k_proj(hidden_states)
        keys = keys.view(
            batch_size,
            query_tokens,
            self.num_key_value_heads,
            self.head_dim,
        ).transpose(1, 2)

        values = self.v_proj(hidden_states)
        values = values.view(
            batch_size,
            query_tokens,
            self.num_key_value_heads,
            self.head_dim,
        ).transpose(1, 2)

        cos, sin = position_embeddings
        query, keys = apply_rotary_pos_emb(query, keys, cos, sin)

        # Reference implementation: attention is calculated per request.
        # Later we can replace this loop with a fused CUDA/Triton kernel.
        outputs = []
        for row, request in enumerate(requests):
            output = paged_attention(
                query[row],
                keys[row],
                values[row],
                cache=paged_cache,
                request=request,
                layer_idx=self.layer_idx,
                start_pos=start_positions[row],
                num_key_value_groups=self.num_key_value_groups,
            )
            outputs.append(output)

        # [batch, heads, query_tokens, head_dim]
        attention_output = torch.stack(outputs, dim=0)

        # Return to [batch, query_tokens, hidden_size] for the decoder layer.
        attention_output = (
            attention_output.transpose(1, 2)
            .contiguous()
            .view(batch_size, query_tokens, -1)
        )
        attention_output = self.o_proj(attention_output)

        # LlamaDecoderLayer expects (attention output, attention weights).
        return attention_output, None