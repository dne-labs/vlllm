# engine/sampler.py

import torch


def sample_token(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_p: float = 1.0,
) -> int:
    """
    Choose one token from the model's next-token logits.

    temperature=0 uses greedy decoding: always pick the highest-scoring token.
    temperature>0 samples from a probability distribution.
    top_p keeps the smallest set of likely tokens whose probability adds up
    to at least top_p, then samples from that set.
    """
    if logits.ndim != 1:
        raise ValueError("logits must be a 1D tensor with one score per token")
    if temperature < 0:
        raise ValueError("temperature cannot be negative")
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be greater than 0 and at most 1")

    # Keep the current behavior: choose the highest-scoring token.
    if temperature == 0:
        return int(torch.argmax(logits).item())

    # Temperature changes how concentrated or varied the probabilities are.
    probabilities = torch.softmax(logits / temperature, dim=-1)

    if top_p < 1.0:
        # Sort tokens from most likely to least likely.
        sorted_probs, sorted_indices = torch.sort(
            probabilities,
            descending=True,
        )
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # Remove tokens after the cumulative probability passes top_p.
        remove_token = cumulative_probs - sorted_probs >= top_p
        sorted_probs[remove_token] = 0.0

        # Restore original vocabulary order and normalize.
        probabilities = torch.zeros_like(probabilities)
        probabilities.scatter_(0, sorted_indices, sorted_probs)
        probabilities /= probabilities.sum()

    # Randomly choose one token according to the remaining probabilities.
    return int(torch.multinomial(probabilities, num_samples=1).item())