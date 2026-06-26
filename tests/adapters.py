from __future__ import annotations

import functools
import io
import itertools
import json
import math
import multiprocessing
import os
import pickle
import time

import einops
import numpy as np
import regex as re
from collections import Counter, defaultdict
from typing import IO, Any, BinaryIO, Iterator, Optional, Callable
from collections.abc import Iterable
from jaxtyping import Float, Int

import numpy.typing as npt
import torch
from torch import Tensor

from cs336_basics.pretokenization_example import find_chunk_boundaries

PAT = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")


class Linear(torch.nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        device: torch.device | None =None,
        dtype: torch.dtype | None=None,
    ) -> None:
        super().__init__()

        std = math.sqrt(2 / (in_features + out_features))
        initialization = torch.nn.init.trunc_normal_(
            torch.empty(out_features, in_features, device=device, dtype=dtype),
            mean=0.0, std=std, a=-3 * std, b=3 * std,
        )
        self.weight = torch.nn.Parameter(initialization)

    def forward(self, x: Float[Tensor, "... in_features"]) -> Float[Tensor, "... out_features"]:
        return einops.einsum(x, self.weight, "... d_in, d_out d_in -> ... d_out")


def run_linear(
    d_in: int,
    d_out: int,
    weights: Float[Tensor, " d_out d_in"],
    in_features: Float[Tensor, " ... d_in"],
) -> Float[Tensor, " ... d_out"]:
    """
    Given the weights of a Linear layer, compute the transformation of a batched input.

    Args:
        in_dim (int): The size of the input dimension
        out_dim (int): The size of the output dimension
        weights (Float[Tensor, "d_out d_in"]): The linear weights to use
        in_features (Float[Tensor, "... d_in"]): The output tensor to apply the function to
    
    Returns:
        Float[Tensor, "... d_out"]: The transformed output of your linear module.
    """
    layer = Linear(d_in, d_out)
    layer.load_state_dict({"weight": weights})
    return layer(in_features)


class Embedding(torch.nn.Module):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        device: torch.device | None =None,
        dtype: torch.dtype | None=None,
    ) -> None:
        super().__init__()

        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

        self.weight = torch.nn.Parameter(
            torch.nn.init.trunc_normal_(
                torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype),
                mean=0.0, std=1.0, a=-3.0, b=3.0,
            )
        )

    def forward(self, input: Int[Tensor, "..."]) -> Float[Tensor, "... d_model"]:
        return self.weight[input]

def run_embedding(
    vocab_size: int,
    d_model: int,
    weights: Float[Tensor, " vocab_size d_model"],
    token_ids: Int[Tensor, " ..."],
) -> Float[Tensor, " ... d_model"]:
    """
    Given the weights of an Embedding layer, get the embeddings for a batch of token ids.

    Args:
        vocab_size (int): The number of embeddings in the vocabulary
        d_model (int): The size of the embedding dimension
        weights (Float[Tensor, "vocab_size d_model"]): The embedding vectors to fetch from
        token_ids (Int[Tensor, "..."]): The set of token ids to fetch from the Embedding layer
    
    Returns:
        Float[Tensor, "... d_model"]: Batch of embeddings returned by your Embedding layer.
    """

    layer = Embedding(vocab_size, d_model)
    layer.load_state_dict({"weight": weights})
    return layer(token_ids)


class SwiGLU(torch.nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()

        self.d_ff = d_ff

        self.silu = SiLU()

        self.w1 = Linear(d_model, self.d_ff)
        self.w2 = Linear(self.d_ff, d_model)
        self.w3 = Linear(d_model, self.d_ff)

    def forward(self, x: Float[Tensor, "... d_model"]) -> Float[Tensor, "... d_model"]:
        silu_x: Float[Tensor, "... d_ff"] = self.silu(self.w1(x))
        w3_x: Float[Tensor, "... d_ff"] = self.w3(x)
        return self.w2(silu_x * w3_x)

def run_swiglu(
    d_model: int,
    d_ff: int,
    w1_weight: Float[Tensor, " d_ff d_model"],
    w2_weight: Float[Tensor, " d_model d_ff"],
    w3_weight: Float[Tensor, " d_ff d_model"],
    in_features: Float[Tensor, " ... d_model"],
) -> Float[Tensor, " ... d_model"]:
    """Given the weights of a SwiGLU network, return
    the output of your implementation with these weights.

    Args:
        d_model (int): Dimensionality of the feedforward input and output.
        d_ff (int): Dimensionality of the up-project happening internally to your swiglu.
        w1_weight (Float[Tensor, "d_ff d_model"]): Stored weights for W1
        w2_weight (Float[Tensor, "d_model d_ff"]): Stored weights for W2
        w3_weight (Float[Tensor, "d_ff d_model"]): Stored weights for W3
        in_features (Float[Tensor, "... d_model"]): Input embeddings to the feed-forward layer.

    Returns:
        Float[Tensor, "... d_model"]: Output embeddings of the same shape as the input embeddings.
    """
    layer = SwiGLU(d_model, d_ff)
    layer.load_state_dict({"w1.weight": w1_weight, "w2.weight": w2_weight, "w3.weight": w3_weight})
    return layer(in_features)


def scaled_dot_product_attention(
    queries: Float[Tensor, "batch_size ... seq_len d_k"],
    keys: Float[Tensor, "batch_size ... seq_len d_k"],
    values: Float[Tensor, "batch_size ... seq_len d_v"],
    mask: Float[Tensor, "seq_len seq_len"] | None = None,
) -> Float[Tensor, "batch_size ... d_v"]:
    d_k = queries.shape[-1]

    scores: Float[Tensor, "batch_size ... seq_len seq_len"] = einops.einsum(
        queries, keys,
        "b ... q d, b ... k d -> b ... q k",
    ) / math.sqrt(d_k)

    if mask is not None:
        mask_bool = mask.to(dtype=torch.bool, device=scores.device)

        while mask_bool.dim() < scores.dim():
            mask_bool = mask_bool.unsqueeze(0)

        scores = scores.masked_fill(~mask_bool, -float("inf"))

        attn_probs = softmax(scores, dim=-1)
        attn_probs = attn_probs * mask_bool.to(dtype=attn_probs.dtype)
        denom = attn_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        attn_probs = attn_probs / denom
    else:
        attn_probs = softmax(scores, dim=-1)

    out: Float[Tensor, "batch_size ... seq_len d_v"] = einops.einsum(
        attn_probs, values,
        "b ... q k, b ... k d -> b ... q d",
    )

    return out



def run_scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys d_k"],
    V: Float[Tensor, " ... values d_v"],
    mask: Float[Tensor, " ... queries keys"] | None = None,
) -> Float[Tensor, " ... queries d_v"]:
    """
    Given key (K), query (Q), and value (V) tensors, return
    the output of your scaled dot product attention implementation.

    Args:
        Q (Float[Tensor, " ... queries d_k"]): Query tensor
        K (Float[Tensor, " ... keys d_k"]): Key tensor
        V (Float[Tensor, " ... values d_v"]): Values tensor
        mask (Float[Tensor, " ... queries keys"] | None): Mask tensor
    Returns:
        Float[Tensor, " ... queries d_v"]: Output of SDPA
    """
    return scaled_dot_product_attention(Q, K, V, mask)


class CausalMultiHeadSelfAttention(torch.nn.Module):
    def __init__(self, d_model: int, num_heads: int, rope: RotaryPositionalEmbedding | None = None):
        super().__init__()

        self.d_model = d_model
        self.num_heads = num_heads

        self.d_k = self.d_v = d_model // num_heads

        self.q_proj = Linear(d_model, num_heads * self.d_k)
        self.k_proj = Linear(d_model, num_heads * self.d_k)
        self.v_proj = Linear(d_model, num_heads * self.d_v)

        self.output_proj = Linear(num_heads * self.d_v, d_model)

        self.rope = rope

    def forward(
        self,
        x: Float[Tensor, "batch seq_len d_model"],
        mask: Float[Tensor, "seq_len seq_len"] | None = None,
        token_positions: Int[Tensor, "batch seq_len"] | None = None,
    ) -> Float[Tensor, "batch seq_len d_model"]:
        b, s = x.shape[:2]

        q: Float[Tensor, "batch seq_len (num_heads d_k)"] = self.q_proj(x)
        k: Float[Tensor, "batch seq_len (num_heads d_k)"] = self.k_proj(x)
        v: Float[Tensor, "batch seq_len (num_heads d_v)"] = self.v_proj(x)

        q = einops.rearrange(q, "b s (h d_k) -> b h s d_k", h=self.num_heads)
        k = einops.rearrange(k, "b s (h d_k) -> b h s d_k", h=self.num_heads)
        v = einops.rearrange(v, "b s (h d_v) -> b h s d_v", h=self.num_heads)

        if self.rope is not None:
            if token_positions is None:
                token_positions = torch.arange(s, device=x.device).unsqueeze(0).expand(b, -1)

            q = einops.rearrange(q, "b h s d -> (b h) s d")
            k = einops.rearrange(k, "b h s d -> (b h) s d")

            token_positions_bh = token_positions.repeat_interleave(self.num_heads, dim=0)

            q = self.rope(q, token_positions_bh)
            k = self.rope(k, token_positions_bh)

            q = einops.rearrange(q, "(b h) s d -> b h s d", b=b, h=self.num_heads)
            k = einops.rearrange(k, "(b h) s d -> b h s d", b=b, h=self.num_heads)

        causal_mask: Float[Tensor, "seq_len seq_len"] = torch.tril(
            torch.ones((s, s), device=x.device, dtype=torch.float32)
        )

        if mask is not None:
            full_mask = causal_mask.to(torch.bool) & mask.to(torch.bool)
        else:
            full_mask = causal_mask.to(torch.bool)

        attn_out: Float[Tensor, "batch num_heads seq_len d_v"] = scaled_dot_product_attention(
            q, k, v, mask=full_mask,
        )

        attn_out = einops.rearrange(attn_out, "b h s d_v -> b s (h d_v)")
        return self.output_proj(attn_out)

def run_multihead_self_attention(
    d_model: int,
    num_heads: int,
    q_proj_weight: Float[Tensor, " d_k d_in"],
    k_proj_weight: Float[Tensor, " d_k d_in"],
    v_proj_weight: Float[Tensor, " d_v d_in"],
    o_proj_weight: Float[Tensor, " d_model d_v"],
    in_features: Float[Tensor, " ... sequence_length d_in"],
) -> Float[Tensor, " ... sequence_length d_out"]:
    """
    Given the key, query, and value projection weights of a naive unbatched
    implementation of multi-head attention, return the output of an optimized batched
    implementation. This implementation should handle the key, query, and value projections
    for all heads in a single matrix multiply.
    This function should not use RoPE.
    See section 3.2.2 of Vaswani et al., 2017.

    Args:
        d_model (int): Dimensionality of the feedforward input and output.
        num_heads (int): Number of heads to use in multi-headed attention.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        q_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the Q projection
        k_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the K projection
        v_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the V projection
        o_proj_weight (Float[Tensor, "d_model d_v"]): Weights for the output projection
        in_features (Float[Tensor, "... sequence_length d_in"]): Tensor to run your implementation on.

    Returns:
        Float[Tensor, " ... sequence_length d_out"]: Tensor with the output of running your optimized, batched multi-headed attention
        implementation with the given QKV projection weights and input features.
    """
    layer = CausalMultiHeadSelfAttention(d_model, num_heads)
    layer.load_state_dict({
        "q_proj.weight": q_proj_weight,
        "k_proj.weight": k_proj_weight,
        "v_proj.weight": v_proj_weight,
        "output_proj.weight": o_proj_weight,
    })
    return layer(in_features)


def run_multihead_self_attention_with_rope(
    d_model: int,
    num_heads: int,
    max_seq_len: int,
    theta: float,
    q_proj_weight: Float[Tensor, " d_k d_in"],
    k_proj_weight: Float[Tensor, " d_k d_in"],
    v_proj_weight: Float[Tensor, " d_v d_in"],
    o_proj_weight: Float[Tensor, " d_model d_v"],
    in_features: Float[Tensor, " ... sequence_length d_in"],
    token_positions: Int[Tensor, " ... sequence_length"] | None = None,
) -> Float[Tensor, " ... sequence_length d_out"]:
    """
    Given the key, query, and value projection weights of a naive unbatched
    implementation of multi-head attention, return the output of an optimized batched
    implementation. This implementation should handle the key, query, and value projections
    for all heads in a single matrix multiply.
    This version of MHA should include RoPE.
    In this case, the RoPE embedding dimension must be the head embedding dimension (d_model // num_heads).
    See section 3.2.2 of Vaswani et al., 2017.

    Args:
        d_model (int): Dimensionality of the feedforward input and output.
        num_heads (int): Number of heads to use in multi-headed attention.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        theta (float): RoPE parameter.
        q_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the Q projection
        k_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the K projection
        v_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the V projection
        o_proj_weight (Float[Tensor, "d_model d_v"]): Weights for the output projection
        in_features (Float[Tensor, "... sequence_length d_in"]): Tensor to run your implementation on.
        token_positions (Int[Tensor, " ... sequence_length"] | None): Optional tensor with the positions of the tokens

    Returns:
        Float[Tensor, " ... sequence_length d_out"]: Tensor with the output of running your optimized, batched multi-headed attention
        implementation with the given QKV projection weights and input features.
    """
    layer = CausalMultiHeadSelfAttention(d_model, num_heads)
    layer.load_state_dict({
        "q_proj.weight": q_proj_weight,
        "k_proj.weight": k_proj_weight,
        "v_proj.weight": v_proj_weight,
        "output_proj.weight": o_proj_weight,
    })
    d_k = d_model // num_heads
    layer.rope = RotaryPositionalEmbedding(theta, d_k, max_seq_len)
    return layer(in_features, token_positions=token_positions)


class RotaryPositionalEmbedding(torch.nn.Module):
    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
        device: torch.device | None =None,
    ):
        super().__init__()

        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        self.device = device

        positions: Int[Tensor, "max_seq_len 1"] = torch.arange(max_seq_len, device=device).unsqueeze(1)
        dim_indices: Int[Tensor, "d_k//2"] = torch.arange(0, d_k, 2, device=device)
        frequencies: Float[Tensor, "d_k//2"] = self.theta ** (-dim_indices.float() / d_k)
        angles: Float[Tensor, "max_seq_len d_k//2"] = positions * frequencies

        self.register_buffer("cos_cached", torch.cos(angles), persistent=False)
        self.register_buffer("sin_cached", torch.sin(angles), persistent=False)

    def forward(
        self,
        x: Float[Tensor, "batch seq_len d_k"],
        token_positions: Int[Tensor, "batch seq_len"],
    ) -> Float[Tensor, "batch seq_len d_k"]:
        cos: Float[Tensor, "batch seq_len d_k//2"] = self.cos_cached[token_positions]
        sin: Float[Tensor, "batch seq_len d_k//2"] = self.sin_cached[token_positions]

        x_even: Float[Tensor, "batch seq_len d_k//2"] = x[..., ::2]
        x_odd: Float[Tensor, "batch seq_len d_k//2"] = x[..., 1::2]

        x_rotated_even: Float[Tensor, "batch seq_len d_k//2"] = x_even * cos - x_odd * sin
        x_rotated_odd: Float[Tensor, "batch seq_len d_k//2"] = x_even * sin + x_odd * cos

        x_out: Float[Tensor, "batch seq_len d_k"] = torch.empty_like(x)
        x_out[..., ::2] = x_rotated_even
        x_out[..., 1::2] = x_rotated_odd

        return x_out


def run_rope(
    d_k: int,
    theta: float,
    max_seq_len: int,
    in_query_or_key: Float[Tensor, " ... sequence_length d_k"],
    token_positions: Int[Tensor, " ... sequence_length"],
) -> Float[Tensor, " ... sequence_length d_k"]:
    """
    Run RoPE for a given input tensor.

    Args:
        d_k (int): Embedding dimension size for the query or key tensor.
        theta (float): RoPE parameter.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        in_query_or_key (Float[Tensor, "... sequence_length d_k"]): Input tensor to run RoPE on.
        token_positions (Int[Tensor, "... sequence_length"]): Tensor of shape (batch_size, sequence_length) with the token positions
    Returns:
        Float[Tensor, " ... sequence_length d_k"]: Tensor with RoPEd input.
    """
    rope = RotaryPositionalEmbedding(theta, d_k, max_seq_len)
    return rope(in_query_or_key, token_positions)


class TransformerBlock(torch.nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        max_seq_len: int,
        theta: float,
    ):
        super().__init__()
        rope = RotaryPositionalEmbedding(theta, d_model // num_heads, max_seq_len)
        self.attn = CausalMultiHeadSelfAttention(d_model, num_heads, rope=rope)
        self.ln1 = RMSNorm(d_model)
        self.ln2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(self, x: Float[Tensor, "batch seq_len d_model"]) -> Float[Tensor, "batch seq_len d_model"]:
        x = self.attn(self.ln1(x)) + x
        x = self.ffn(self.ln2(x)) + x
        return x


def run_transformer_block(
    d_model: int,
    num_heads: int,
    d_ff: int,
    max_seq_len: int,
    theta: float,
    weights: dict[str, Tensor],
    in_features: Float[Tensor, " batch sequence_length d_model"],
) -> Float[Tensor, " batch sequence_length d_model"]:
    """
    Given the weights of a pre-norm Transformer block and input features,
    return the output of running the Transformer block on the input features.

    This function should use RoPE.
    Depending on your implementation, you may simply need to pass the relevant args
    to your TransformerBlock constructor, or you may need to initialize your own RoPE
    class and pass that instead.

    Args:
        d_model (int): The dimensionality of the Transformer block input.
        num_heads (int): Number of heads to use in multi-headed attention. `d_model` must be
            evenly divisible by `num_heads`.
        d_ff (int): Dimensionality of the feed-forward inner layer.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        theta (float): RoPE parameter.
        weights (dict[str, Tensor]):
            State dict of our reference implementation.
            The keys of this dictionary are:
            - `attn.q_proj.weight`
                The query projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.q_proj.weight == torch.cat([q_heads.0.weight, ..., q_heads.N.weight], dim=0)`.
            - `attn.k_proj.weight`
                The key projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.k_proj.weight == torch.cat([k_heads.0.weight, ..., k_heads.N.weight], dim=0)`.
            - `attn.v_proj.weight`
                The value projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_v),
                so `attn.v_proj.weight == torch.cat([v_heads.0.weight, ..., v_heads.N.weight], dim=0)`.
            - `attn.output_proj.weight`
                Weight of the multi-head self-attention output projection
                Shape is (d_model, d_model).
            - `ln1.weight`
                Weights of affine transform for the first RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `ffn.w1.weight`
                Weight of the first linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `ffn.w2.weight`
                Weight of the second linear transformation in the FFN.
                Shape is (d_ff, d_model).
            - `ffn.w3.weight`
                Weight of the third linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `ln2.weight`
                Weights of affine transform for the second RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
        in_features (Float[Tensor, "batch sequence_length d_model"]):
            Tensor to run your implementation on.

    Returns:
        Float[Tensor, "batch sequence_length d_model"] Tensor with the output of
        running the Transformer block on the input features while using RoPE.
    """
    layer = TransformerBlock(d_model, num_heads, d_ff, max_seq_len, theta)
    layer.load_state_dict(weights)
    return layer(in_features)


class TransformerLM(torch.nn.Module):
    def __init__(
        self,
        vocal_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float,
    ):
        super().__init__()

        self.config = {
            "vocal_size": vocal_size,
            "context_length": context_length,
            "d_model": d_model,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "d_ff": d_ff,
            "rope_theta": rope_theta,
        }

        self.token_embeddings = Embedding(vocal_size, d_model)
        self.layers = torch.nn.ModuleList(
            [
                TransformerBlock(d_model, num_heads, d_ff, context_length, rope_theta)
                for _ in range(num_layers)
            ]
        )
        self.ln_final = RMSNorm(d_model)
        self.lm_head = Linear(d_model, vocal_size)

    def forward(self, x: Int[Tensor, "batch seq_len"]) -> Float[Tensor, "batch seq_len vocab_size"]:
        x = self.token_embeddings(x)
        for layer in self.layers:
            x = layer(x)
        x = self.ln_final(x)
        x = self.lm_head(x)
        return x

def run_transformer_lm(
    vocab_size: int,
    context_length: int,
    d_model: int,
    num_layers: int,
    num_heads: int,
    d_ff: int,
    rope_theta: float,
    weights: dict[str, Tensor],
    in_indices: Int[Tensor, " batch_size sequence_length"],
) -> Float[Tensor, " batch_size sequence_length vocab_size"]:
    """Given the weights of a Transformer language model and input indices,
    return the output of running a forward pass on the input indices.

    This function should use RoPE.

    Args:
        vocab_size (int): The number of unique items in the output vocabulary to be predicted.
        context_length (int): The maximum number of tokens to process at once.
        d_model (int): The dimensionality of the model embeddings and sublayer outputs.
        num_layers (int): The number of Transformer layers to use.
        num_heads (int): Number of heads to use in multi-headed attention. `d_model` must be
            evenly divisible by `num_heads`.
        d_ff (int): Dimensionality of the feed-forward inner layer (section 3.3).
        rope_theta (float): The RoPE $Theta$ parameter.
        weights (dict[str, Tensor]): 
            State dict of our reference implementation. {num_layers} refers to an
            integer between `0` and `num_layers - 1` (the layer index).
            The keys of this dictionary are:
            - `token_embeddings.weight`
                Token embedding matrix. Shape is (vocab_size, d_model).
            - `layers.{num_layers}.attn.q_proj.weight`
                The query projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.q_proj.weight == torch.cat([q_heads.0.weight, ..., q_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.k_proj.weight`
                The key projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.k_proj.weight == torch.cat([k_heads.0.weight, ..., k_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.v_proj.weight`
                The value projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_v),
                so `attn.v_proj.weight == torch.cat([v_heads.0.weight, ..., v_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.output_proj.weight`
                Weight of the multi-head self-attention output projection
                Shape is ((d_model / num_heads) * num_heads, d_model).
            - `layers.{num_layers}.ln1.weight`
                Weights of affine transform for the first RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `layers.{num_layers}.ffn.w1.weight`
                Weight of the first linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `layers.{num_layers}.ffn.w2.weight`
                Weight of the second linear transformation in the FFN.
                Shape is (d_ff, d_model).
            - `layers.{num_layers}.ffn.w3.weight`
                Weight of the third linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `layers.{num_layers}.ln2.weight`
                Weights of affine transform for the second RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `ln_final.weight`
                Weights of affine transform for RMSNorm applied to the output of the final transformer block.
                Shape is (d_model, ).
            - `lm_head.weight`
                Weights of the language model output embedding.
                Shape is (vocab_size, d_model).
        in_indices (Int[Tensor, "batch_size sequence_length"]) Tensor with input indices to run the language model on. Shape is (batch_size, sequence_length), where
            `sequence_length` is at most `context_length`.

    Returns:
        Float[Tensor, "batch_size sequence_length vocab_size"]: Tensor with the predicted unnormalized
        next-word distribution for each token.
    """
    layer = TransformerLM(vocab_size, context_length, d_model, num_layers, num_heads, d_ff, rope_theta)
    layer.load_state_dict(weights)
    return layer(in_indices)


class RMSNorm(torch.nn.Module):
    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device: torch.device | None =None,
        dtype: torch.dtype | None=None,
    ):
        super().__init__()

        self.d_model = d_model
        self.eps = eps

        self.weight = torch.nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: Float[Tensor, "batch seq_len d_model"]) -> Float[Tensor, "batch seq_len d_model"]:
        in_type = x.dtype

        x = x.to(torch.float32)

        rms_a: Float[Tensor, "batch seq_len 1"] = torch.rsqrt((1 / self.d_model) * x.pow(2).sum(-1, keepdim=True) + self.eps)
        result: Float[Tensor, "batch seq_len d_model"] = rms_a * x * self.weight

        return result.to(in_type)

def run_rmsnorm(
    d_model: int,
    eps: float,
    weights: Float[Tensor, " d_model"],
    in_features: Float[Tensor, " ... d_model"],
) -> Float[Tensor, " ... d_model"]:
    """Given the weights of a RMSNorm affine transform,
    return the output of running RMSNorm on the input features.

    Args:
        d_model (int): The dimensionality of the RMSNorm input.
        eps: (float): A value added to the denominator for numerical stability.
        weights (Float[Tensor, "d_model"]): RMSNorm weights.
        in_features (Float[Tensor, "... d_model"]): Input features to run RMSNorm on. Can have arbitrary leading
            dimensions.

    Returns:
        Float[Tensor,"... d_model"]: Tensor of with the same shape as `in_features` with the output of running
        RMSNorm of the `in_features`.
    """
    layer = RMSNorm(d_model, eps=eps)
    layer.load_state_dict({"weight": weights})
    return layer(in_features)


class SiLU(torch.nn.Module):
    def __init__(self, device: torch.device | None =None, dtype: torch.dtype | None=None):
        super().__init__()
        self.device = device
        self.dtype = dtype

    def forward(self, x: Float[Tensor, "... d_model"]) -> Float[Tensor, "... d_model"]:
        in_type = x.dtype
        x = x.to(torch.float32)
        result = x * torch.sigmoid(x)
        return result.to(in_type)


def run_silu(in_features: Float[Tensor, " ..."]) -> Float[Tensor, " ..."]:
    """Given a tensor of inputs, return the output of applying SiLU
    to each element.

    Args:
        in_features(Float[Tensor, "..."]): Input features to run SiLU on. Shape is arbitrary.

    Returns:
        Float[Tensor,"..."]: of with the same shape as `in_features` with the output of applying
        SiLU to each element.
    """
    layer = SiLU()
    return layer(in_features)


def get_batch(dataset: npt.NDArray, batch_size: int, context_length: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    def iterate_sequences(dataset_, context_length_: int):
        while True:
            i = np.random.randint(0, len(dataset_) - context_length_)
            yield dataset_[i:i + context_length_], dataset_[i + 1:i + context_length_ + 1]

    prefix, postfix = zip(*itertools.islice(iterate_sequences(dataset, context_length), batch_size))
    prefix_tensor = torch.from_numpy(np.array(prefix, dtype=np.int64)).to(device)
    postfix_tensor = torch.from_numpy(np.array(postfix, dtype=np.int64)).to(device)
    return prefix_tensor, postfix_tensor


def run_get_batch(
    dataset: npt.NDArray, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Given a dataset (a 1D numpy array of integers) and a desired batch size and
    context length, sample language modeling input sequences and their corresponding
    labels from the dataset.

    Args:
        dataset (np.array): 1D numpy array of integer token IDs in the dataset.
        batch_size (int): Desired batch size to sample.
        context_length (int): Desired context length of each sampled example.
        device (str): PyTorch device string (e.g., 'cpu' or 'cuda:0') indicating the device
            to place the sampled input sequences and labels on.

    Returns:
        Tuple of torch.LongTensors of shape (batch_size, context_length). The first tuple item
        is the sampled input sequences, and the second tuple item is the corresponding
        language modeling labels.
    """
    return get_batch(dataset, batch_size, context_length, device)


def softmax(in_features: Float[Tensor, "..."], dim: int) -> Float[Tensor, "..."]:
    in_normalized = in_features - in_features.max(dim=dim, keepdim=True).values
    exp = torch.exp(in_normalized)
    exp_sum = exp.sum(dim=dim, keepdim=True)
    return exp / exp_sum


def run_softmax(in_features: Float[Tensor, " ..."], dim: int) -> Float[Tensor, " ..."]:
    """
    Given a tensor of inputs, return the output of softmaxing the given `dim`
    of the input.

    Args:
        in_features (Float[Tensor, "..."]): Input features to softmax. Shape is arbitrary.
        dim (int): Dimension of the `in_features` to apply softmax to.

    Returns:
        Float[Tensor, "..."]: Tensor of with the same shape as `in_features` with the output of
        softmax normalizing the specified `dim`.
    """
    return softmax(in_features, dim)


def cross_entropy(inputs: Float[Tensor, " batch_size vocab_size"], targets: Int[Tensor, " batch_size"]) -> Float[Tensor, ""]:
    shifted_inputs = inputs - inputs.max(dim=-1, keepdim=True).values
    esl_inputs = torch.log(torch.exp(shifted_inputs).sum(dim=-1))
    target_inputs = shifted_inputs[torch.arange(targets.shape[0]), targets]
    losses = -target_inputs + esl_inputs
    return losses.mean()


def run_cross_entropy(inputs: Float[Tensor, " batch_size vocab_size"], targets: Int[Tensor, " batch_size"]) -> Float[Tensor, ""]:
    """Given a tensor of inputs and targets, compute the average cross-entropy
    loss across examples.

    Args:
        inputs (Float[Tensor, "batch_size vocab_size"]): inputs[i][j] is the
            unnormalized logit of jth class for the ith example.
        targets (Int[Tensor, "batch_size"]): Tensor of shape (batch_size,) with the index of the correct class.
            Each value must be between 0 and `num_classes - 1`.

    Returns:
        Float[Tensor, ""]: The average cross-entropy loss across examples.
    """
    return cross_entropy(inputs, targets)


def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
    eps = 1e-6
    params_list = list(parameters)

    total_norm = 0.0
    for p in params_list:
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    total_norm = total_norm ** 0.5

    if max_l2_norm < total_norm:
        clip_coef = max_l2_norm / (total_norm + eps)
        for p in params_list:
            if p.grad is not None:
                p.grad.data.mul_(clip_coef)


def run_gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
    """Given a set of parameters, clip their combined gradients to have l2 norm at most max_l2_norm.

    Args:
        parameters (Iterable[torch.nn.Parameter]): collection of trainable parameters.
        max_l2_norm (float): a positive value containing the maximum l2-norm.

    The gradients of the parameters (parameter.grad) should be modified in-place.
    """
    return gradient_clipping(parameters, max_l2_norm)


class AdamW(torch.optim.Optimizer):
    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
        }
        super().__init__(params, defaults)

        self.m = {p: torch.zeros_like(p, memory_format=torch.preserve_format) for p in self.param_groups[0]["params"]}
        self.v = {p: torch.zeros_like(p, memory_format=torch.preserve_format) for p in self.param_groups[0]["params"]}

    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]
                t = state.get("t", 1)
                grad = p.grad.data

                self.m[p] = group["betas"][0] * self.m[p] + (1 - group["betas"][0]) * grad
                self.v[p] = group["betas"][1] * self.v[p] + (1 - group["betas"][1]) * (grad ** 2)

                a_t = group["lr"] / (1 - group["betas"][0] ** t) * math.sqrt(1 - group["betas"][1] ** t)

                p.data.addcdiv_(self.m[p], self.v[p].sqrt() + group["eps"], value=-a_t)
                p.data.add_(p.data, alpha=-group["lr"] * group["weight_decay"])

                state["t"] = t + 1

        return loss


def get_adamw_cls() -> type[torch.optim.Optimizer]:
    """
    Returns a torch.optim.Optimizer that implements AdamW.
    """
    return AdamW


def lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
):
    if it < warmup_iters:
        return max_learning_rate * it / warmup_iters
    elif it <= cosine_cycle_iters:
        cos_lr = 1 + math.cos(math.pi * (it - warmup_iters) / (cosine_cycle_iters - warmup_iters))
        return min_learning_rate + 0.5 * (max_learning_rate - min_learning_rate) * cos_lr
    else:
        return min_learning_rate


def run_get_lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
):
    """
    Given the parameters of a cosine learning rate decay schedule (with linear
    warmup) and an iteration number, return the learning rate at the given
    iteration under the specified schedule.

    Args:
        it (int): Iteration number to get learning rate for.
        max_learning_rate (float): alpha_max, the maximum learning rate for
            cosine learning rate schedule (with warmup).
        min_learning_rate (float): alpha_min, the minimum / final learning rate for
            the cosine learning rate schedule (with warmup).
        warmup_iters (int): T_w, the number of iterations to linearly warm-up
            the learning rate.
        cosine_cycle_iters (int): T_c, the number of cosine annealing iterations.

    Returns:
        Learning rate at the given iteration under the specified schedule.
    """
    return lr_cosine_schedule(it, max_learning_rate, min_learning_rate, warmup_iters, cosine_cycle_iters)


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
) -> None:
    torch.save((model.state_dict(), optimizer.state_dict(), iteration), out)


def run_save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
):
    """
    Given a model, optimizer, and an iteration number, serialize them to disk.

    Args:
        model (torch.nn.Module): Serialize the state of this model.
        optimizer (torch.optim.Optimizer): Serialize the state of this optimizer.
        iteration (int): Serialize this value, which represents the number of training iterations
            we've completed.
        out (str | os.PathLike | BinaryIO | IO[bytes]): Path or file-like object to serialize the model, optimizer, and iteration to.
    """
    save_checkpoint(model, optimizer, iteration, out)


def load_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    in_: str | os.PathLike | BinaryIO | IO[bytes],
) -> int:
    model_state, optimizer_state, iteration = torch.load(in_)
    model.load_state_dict(model_state)
    optimizer.load_state_dict(optimizer_state)
    return iteration


def run_load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
):
    """
    Given a serialized checkpoint (path or file-like object), restore the
    serialized state to the given model and optimizer.
    Return the number of iterations that we previously serialized in
    the checkpoint.

    Args:
        src (str | os.PathLike | BinaryIO | IO[bytes]): Path or file-like object to serialized checkpoint.
        model (torch.nn.Module): Restore the state of this model.
        optimizer (torch.optim.Optimizer): Restore the state of this optimizer.
    Returns:
        int: the previously-serialized number of iterations.
    """
    return load_checkpoint(model, optimizer, src)


class BPETokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        self.vocab = vocab
        self.encoder = {v: k for k, v in vocab.items()}
        self.bpe_ranks = {pair: i for i, pair in enumerate(merges)}
        self.special_tokens = special_tokens or []

        specials_pattern = "|".join(re.escape(t) for t in sorted(self.special_tokens, key=len, reverse=True))
        self._specials_pattern_compiled = re.compile(f"({specials_pattern})")

        for b in range(256):
            token = bytes([b])
            if token not in self.encoder:
                token_id = max(self.vocab.keys(), default=-1) + 1
                self.vocab[token_id] = token
                self.encoder[token] = token_id

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str,
        merges_filepath: str,
        special_tokens: list[str] | None = None,
    ) -> "BPETokenizer":
        with open(vocab_filepath, "rb") as f:
            vocab = pickle.load(f)

        with open(merges_filepath, "rb") as f:
            merges = pickle.load(f)

        # Ensure special tokens exist in the vocab
        st = special_tokens or []
        next_id = max(vocab.keys(), default=-1) + 1
        existing_values = set(vocab.values())
        for s in st:
            b = s.encode("utf-8")
            if b not in existing_values:
                vocab[next_id] = b
                next_id += 1

        return cls(vocab, merges, st)

    def _pretokenize_with_specials(self, text: str) -> Iterator[tuple[str, bool]]:
        """Splits text into pre-tokens while preserving special tokens."""
        if not text:
            return

        if not self.special_tokens:
            for m in PAT.finditer(text):
                yield m.group(), False
        else:
            pieces = self._specials_pattern_compiled.split(text)

            for index, piece in enumerate(pieces):
                if piece == "":
                    continue

                if index % 2 == 1:
                    yield piece, True
                else:
                    for m in PAT.finditer(piece):
                        yield m.group(), False

    def _get_pairs(self, word: list[bytes]) -> set[tuple[bytes, bytes]]:
        """Return set of symbol pairs in a word."""
        return {(word[i], word[i + 1]) for i in range(len(word) - 1)}

    def _merge_bpe_pairs(self, token: bytes) -> list[bytes]:
        """Apply BPE merges to one token."""

        word = [bytes([b]) for b in token]
        if not word:
            return []

        pairs = self._get_pairs(word)

        while True:
            ranked_pairs = [(self.bpe_ranks[p], p) for p in pairs if p in self.bpe_ranks]
            if not ranked_pairs:
                break
            _, best_pair = min(ranked_pairs)

            first, second = best_pair
            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                except ValueError:
                    new_word.extend(word[i:])
                    break
                new_word.extend(word[i:j])
                if j < len(word) - 1 and word[j + 1] == second:
                    new_word.append(first + second)
                    i = j + 2
                else:
                    new_word.append(word[j])
                    i = j + 1

            word = new_word
            if len(word) == 1:
                break
            pairs = self._get_pairs(word)

        return word

    def encode(self, text: str) -> list[int]:
        pre_tokens = list(self._pretokenize_with_specials(text))
        tokens: list[int] = []
        for token_text, is_special in pre_tokens:
            if is_special:
                token_id = self.encoder[token_text.encode("utf-8")]
                tokens.append(token_id)
            else:
                for subtoken in self._merge_bpe_pairs(token_text.encode("utf-8")):
                    token_id = self.encoder.get(subtoken)
                    tokens.append(token_id)
        return tokens

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for it in iterable:
            yield from self.encode(it)

    def decode(self, ids: list[int]) -> str:
        byte_seq = b"".join(self.vocab[i] for i in ids if i in self.vocab)
        return byte_seq.decode("utf-8", errors="replace")

    @functools.cached_property
    def eos_token(self) -> int:
        return self.encoder[b"<|endoftext|>"]


def get_tokenizer(
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
    special_tokens: list[str] | None = None,
) -> BPETokenizer:
    """Given a vocabulary, a list of merges, and a list of special tokens,
    return a BPE tokenizer that uses the provided vocab, merges, and special tokens.

    Args:
        vocab (dict[int, bytes]): The tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
            to bytes (token bytes)
        merges (list[tuple[bytes, bytes]]): BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
            representing that <token1> was merged with <token2>.
            Merges are ordered by order of creation.
        special_tokens (list[str] | None): A list of string special tokens for the tokenizer. These strings will never
            be split into multiple tokens, and will always be kept as a single token.

    Returns:
        A BPE tokenizer that uses the provided vocab, merges, and special tokens.
    """
    return BPETokenizer(vocab, merges, special_tokens)


def _get_pretokens(file_obj, special_tokens: list[str]) -> Iterator[str]:
    text = file_obj.read()
    special_tokens_joined = "|".join(re.escape(t) for t in special_tokens)
    for line_chunk in re.split(special_tokens_joined, text):
        yield from [x.group() for x in PAT.finditer(line_chunk)]

def execute(inputs) -> list[str]:
    file_name, special_tokens, start, end = inputs
    with open(file_name, "rb") as file_obj:
        file_obj.seek(start)
        chunk = file_obj.read(end - start).decode("utf-8", errors="ignore")
    return list(_get_pretokens(io.StringIO(chunk), special_tokens))


def _get_pretokens_multiprocessing(file_obj, special_tokens: list[str], processors: int) -> Iterator[str]:
    boundaries = find_chunk_boundaries(
        file_obj, processors, "<|endoftext|>".encode("utf-8")
    )

    file_path = file_obj.name

    inputs = ((file_path, special_tokens, start, end) for (start, end) in zip(boundaries[:-1], boundaries[1:]))

    with multiprocessing.Pool(processes=processors) as pool:
        for chunked_pretokens in pool.imap_unordered(execute, inputs):
            yield from chunked_pretokens


def _merge_pair(token_seq: tuple[bytes, ...], pair: tuple[bytes, bytes], merged_pair: bytes) -> tuple[bytes, ...]:
    """Helper to merge pairs in a token sequence."""
    new_token_seq = []
    i = 0
    while i < len(token_seq):
        if i < len(token_seq) - 1 and token_seq[i] == pair[0] and token_seq[i + 1] == pair[1]:
            new_token_seq.append(merged_pair)
            i += 2
        else:
            new_token_seq.append(token_seq[i])
            i += 1
    return tuple(new_token_seq)


def run_train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Given the path to an input corpus, run train a BPE tokenizer and
    output its vocabulary and merges.

    Args:
        input_path (str | os.PathLike): Path to BPE tokenizer training data.
        vocab_size (int): Total number of items in the tokenizer's vocabulary (including special tokens).
        special_tokens (list[str]): A list of string special tokens to be added to the tokenizer vocabulary.
            These strings will never be split into multiple tokens, and will always be
            kept as a single token. If these special tokens occur in the `input_path`,
            they are treated as any other string.

    Returns:
        tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
            vocab:
                The trained tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
                to bytes (token bytes)
            merges:
                BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
                representing that <token1> was merged with <token2>.
                Merges are ordered by order of creation.
    """
    vocab: dict[int, bytes] = {
        x: bytes([x]) for x in range(256)
    } | {
        x: s.encode("utf-8") for x, s in enumerate(special_tokens, 256)
    }
    merges: list[tuple[bytes, bytes]] = []

    # Decompose and count frequencies of pre-tokens in the input file.
    t_start = time.time()
    with open(input_path, "rb") as f:
        pre_tokens = _get_pretokens_multiprocessing(f, special_tokens=special_tokens, processors=os.cpu_count() or 1)
        tokens_freq = Counter(
            tuple(bytes([x]) for x in pre_token.encode("utf-8")) for pre_token in pre_tokens
        )
    print(f"Token frequency counting took {time.time() - t_start:.2f} seconds, total {len(tokens_freq)} tokens")

    # Count byte-pairs and cache them.
    t_start = time.time()
    pair_cache: dict[tuple[bytes, bytes], set[tuple[bytes, ...]]] = defaultdict(set)
    pair_count: dict[tuple[bytes, bytes], int] = defaultdict(int)
    for token_seq, freq in tokens_freq.items():
        for t1, t2 in zip(token_seq, itertools.islice(token_seq, 1, None)):
            pair_count[(t1, t2)] += freq
            pair_cache[(t1, t2)].add(token_seq)
    print(f"Byte-pair counting took {time.time() - t_start:.2f} seconds, total {len(pair_count)} byte-pairs")

    t_start = time.time()

    while len(vocab) < vocab_size:
        if not pair_count:
            break
        # Find the most frequent pair, breaking ties by the pair's value
        pair = max(pair_count, key=lambda p: (pair_count[p], p))

        merges.append(pair)
        merged_pair = pair[0] + pair[1]
        vocab[len(vocab)] = merged_pair

        # Create a list to iterate over, as pair_cache will be modified
        sequences_to_update = list(pair_cache[pair])
        for token_seq in sequences_to_update:
            if token_seq not in tokens_freq:
                continue

            freq = tokens_freq.pop(token_seq)

            # Decrement counts for pairs in the old token sequence
            for p in zip(token_seq, itertools.islice(token_seq, 1, None)):
                pair_count[p] -= freq
                if p in pair_cache:
                    pair_cache[p].discard(token_seq)
                if pair_count[p] == 0:
                    del pair_count[p]
                    del pair_cache[p]

            # Merge the pair to create a new token sequence
            new_token_seq = _merge_pair(token_seq, pair, merged_pair)
            tokens_freq[new_token_seq] += freq

            # Increment counts for pairs in the new token sequence
            for p in zip(new_token_seq, itertools.islice(new_token_seq, 1, None)):
                pair_count[p] += freq
                pair_cache[p].add(new_token_seq)

        # Clean up the merged pair
        if pair in pair_count:
            del pair_count[pair]
        if pair in pair_cache:
            del pair_cache[pair]

    print(f"Merging pairs took: {time.time() - t_start:.2f} seconds")

    return vocab, merges
