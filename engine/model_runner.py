from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine.paged_attention import PagedLlamaAttention
from engine.request import InferenceRequest, RequestStatus
from engine.sampler import sample_token


@dataclass
class SequenceState:
    cached_tokens: int
    pending_token_id: int


class ModelRunner:
    def __init__(
        self,
        model_id: str = "HuggingFaceTB/SmolLM2-135M-Instruct",
    ):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU not found.")

        self.device = torch.device("cuda")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
        ).to(self.device)
        self.model.eval()

        # This adapter currently targets Llama-based causal language models.
        if not hasattr(self.model, "model") or not hasattr(
            self.model.model, "layers"
        ):
            raise TypeError("Expected a Llama-style causal language model")

        for layer in self.model.model.layers:
            layer.self_attn = PagedLlamaAttention(layer.self_attn)

        self.paged_cache = None
        self.states: dict[str, SequenceState] = {}

    def attach_paged_cache(self, paged_cache) -> None:
        self.paged_cache = paged_cache

    def tokenize_prompt(self, prompt: str) -> list[int]:
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
        )

    @torch.inference_mode()
    def _forward(
        self,
        requests: list[InferenceRequest],
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        start_positions: list[int],
    ):
        if self.paged_cache is None:
            raise RuntimeError("Paged cache has not been attached")

        return self.model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            position_ids=position_ids,
            use_cache=False,
            paged_cache=self.paged_cache,
            requests=requests,
            start_positions=start_positions,
        )

    def _record_token(
        self,
        request: InferenceRequest,
        token_id: int,
    ) -> None:
        request.add_token(token_id)

        eos_ids = self.model.generation_config.eos_token_id
        if isinstance(eos_ids, int):
            eos_ids = [eos_ids]

        if (
            token_id in (eos_ids or [])
            and request.status == RequestStatus.RUNNING
        ):
            request.finish()

        self.states[request.request_id].pending_token_id = token_id

    @torch.inference_mode()
    def prefill(self, request: InferenceRequest) -> int:
        """Process a new prompt and sample its first generated token."""
        if self.paged_cache is None:
            raise RuntimeError("Paged cache has not been attached")
        if request.status != RequestStatus.RUNNING:
            raise ValueError("Request must be running before prefill")

        input_ids = torch.tensor(
            [request.prompt_token_ids],
            dtype=torch.long,
            device=self.device,
        )
        prompt_length = input_ids.shape[1]
        position_ids = torch.arange(
            prompt_length,
            dtype=torch.long,
            device=self.device,
        ).unsqueeze(0)

        output = self._forward(
            requests=[request],
            input_ids=input_ids,
            position_ids=position_ids,
            start_positions=[0],
        )

        token_id = sample_token(
            output.logits[0, -1, :],
            temperature=getattr(request, "temperature", 0.0),
            top_p=getattr(request, "top_p", 1.0),
        )

        self.states[request.request_id] = SequenceState(
            cached_tokens=prompt_length,
            pending_token_id=token_id,
        )
        self._record_token(request, token_id)
        return token_id

    @torch.inference_mode()
    def decode_batch(
        self,
        requests: list[InferenceRequest],
    ) -> dict[str, int]:
        """Decode one token for each active request in a shared model call."""
        requests = [
            request
            for request in requests
            if request.status == RequestStatus.RUNNING
        ]
        if not requests:
            return {}

        states = [self.states[request.request_id] for request in requests]

        input_ids = torch.tensor(
            [[state.pending_token_id] for state in states],
            dtype=torch.long,
            device=self.device,
        )
        position_ids = torch.tensor(
            [[state.cached_tokens] for state in states],
            dtype=torch.long,
            device=self.device,
        )
        start_positions = [state.cached_tokens for state in states]

        output = self._forward(
            requests=requests,
            input_ids=input_ids,
            position_ids=position_ids,
            start_positions=start_positions,
        )

        results = {}
        for row, (request, state) in enumerate(zip(requests, states)):
            # The pending token was just written into the paged KV cache.
            state.cached_tokens += 1

            token_id = sample_token(
                output.logits[row, -1, :],
                temperature=getattr(request, "temperature", 0.0),
                top_p=getattr(request, "top_p", 1.0),
            )
            self._record_token(request, token_id)
            results[request.request_id] = token_id

        return results

    def release(self, request_id: str) -> None:
        self.states.pop(request_id, None)