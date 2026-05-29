from typing import Any

from jaxtyping import Float, Int
import torch
from torch import Tensor

from tests import adapters


def decode(
    sequence: Float[Tensor, "seq_len vocab_size"],
    temperature: float = 0.0,
    top_p: float = 0.0,
) -> Int[Tensor, "1"]:
    if temperature < 0.0:
        raise ValueError("Temperature must be non-negative")

    last_logits = sequence[-1]

    if temperature == 0.0:
        return torch.argmax(last_logits, dim=-1, keepdim=True)

    probs = adapters.softmax(last_logits / temperature, dim=-1)

    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[1:] = sorted_indices_to_remove[:-1].clone()
        sorted_indices_to_remove[0] = False  # Keep at least one token

        indices_to_remove = sorted_indices[sorted_indices_to_remove]
        probs[indices_to_remove] = 0.0

        probs = probs / probs.sum()

    return torch.multinomial(probs, num_samples=1)


def process_input(
    tokenizer: adapters.BPETokenizer,
    model: adapters.TransformerLM,
    prompt: str,
    temperature: float,
    top_p: float,
    max_length: int,
):
    model.eval()
    generated_tokens = []
    input_ids = tokenizer.encode(prompt)

    with torch.no_grad():
        while len(generated_tokens) < max_length:
            ids = torch.tensor(input_ids + generated_tokens, dtype=torch.long, device=next(model.parameters()).device)
            if ids.shape[-1] >= model.config["context_length"]:
                ids = ids[-model.config["context_length"]:]
            logits = model(ids.unsqueeze(0))[0]
            sampled_token = decode(logits, temperature, top_p).item()
            if sampled_token == tokenizer.eos_token:
                break
            generated_tokens.append(sampled_token)

    return tokenizer.decode(generated_tokens)
