# Copyright 2026 MOPD-Layerwise contributors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
"""Raw LayerwiseOPD readouts, supports and objective reductions."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Sequence
import torch
import torch.nn.functional as F
from torch import Tensor, nn

def parse_layer_ids(value: str | Sequence[int]) -> tuple[int, ...]:
    """Parse explicit post-block layer IDs and reject ambiguous mappings.

    Layer indices are explicit post-block IDs.
    """
    if isinstance(value, str):
        stripped = value.strip().lower()
        if stripped == "last":
            raise ValueError(
                "layer sentinel 'last' is not an explicit block ID; "
                "parse_layer_ids only accepts explicit integer IDs"
            )
        try:
            layers = tuple(int(part.strip()) for part in value.split(",") if part.strip())
        except ValueError as exc:
            raise ValueError(f"invalid distribution layer list {value!r}") from exc
    else:
        layers = tuple(int(layer) for layer in value)
    if not layers or len(set(layers)) != len(layers) or any(layer < 0 for layer in layers):
        raise ValueError(f"distribution layers must be distinct non-negative integers, got {layers}")
    return layers

def resolve_decoder_blocks(model: nn.Module) -> nn.ModuleList:
    """Return the HF decoder block list (``model.model.layers`` / ``transformer.h``)."""
    base = getattr(model, "module", model)
    backbone = getattr(base, "model", None)
    blocks = getattr(backbone, "layers", None) if backbone is not None else None
    if blocks is None:
        transformer = getattr(base, "transformer", None)
        blocks = getattr(transformer, "h", None) if transformer is not None else None
    if not isinstance(blocks, nn.ModuleList) or len(blocks) == 0:
        raise ValueError("stochastic distribution requires a decoder ModuleList at model.layers or transformer.h")
    return blocks

def _load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object in {path}")
    return value

def load_selected_vocab_ids(mapping_path: str | Path | None) -> Tensor | None:
    """Load an optional vocabulary subset; ``None`` means the complete LM-head vocab."""
    if mapping_path is None or str(mapping_path).strip().lower() in {"", "none", "null"}:
        return None
    mapping = Path(mapping_path).expanduser().resolve()
    mapping_payload = _load_json(mapping)
    if mapping_payload.get("mapping_type") != "identical_tokenizer_ids":
        raise ValueError("alignment supports only identical_tokenizer_ids mappings")
    entries = mapping_payload.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("alignment mapping contains no entries")
    token_ids = [entry.get("token_id") for entry in entries]
    if not all(isinstance(token_id, int) and token_id >= 0 for token_id in token_ids):
        raise ValueError("alignment mapping has invalid token IDs")
    if len(token_ids) != len(set(token_ids)):
        raise ValueError("alignment mapping has duplicate token IDs")
    return torch.tensor(token_ids, dtype=torch.long)

def resolve_final_norm_and_lm_head(model: nn.Module) -> tuple[nn.Module, nn.Module]:
    """Find the final norm and unembedding for decoder-only Hugging Face models."""
    base = getattr(model, "module", model)
    backbone = getattr(base, "model", None)
    norm = getattr(backbone, "norm", None)
    if norm is None:
        transformer = getattr(base, "transformer", None)
        norm = getattr(transformer, "ln_f", None)
    lm_head = getattr(base, "lm_head", None)
    if lm_head is None and hasattr(base, "get_output_embeddings"):
        lm_head = base.get_output_embeddings()
    if not isinstance(norm, nn.Module) or not isinstance(lm_head, nn.Module):
        raise ValueError(
            "distribution currently requires a decoder model exposing model.norm/transformer.ln_f and lm_head"
        )
    return norm, lm_head

def validate_layerwise_opd_sample_one_layer(
    enabled: bool,
    *,
    gradient_routing: str,
    aggregation: str,
) -> None:
    """Validate the deliberately narrow sampled-one-layer raw OPD mode."""
    if not enabled:
        return
    if gradient_routing != "raw":
        raise ValueError(
            "sample-one-layer LayerwiseOPD requires layerwise_opd_gradient_routing=raw"
        )
    if aggregation != "legacy_additive":
        raise ValueError(
            "sample-one-layer LayerwiseOPD requires layerwise_opd_aggregation=legacy_additive"
        )

def layerwise_opd_round_robin_slot(cursor: int, num_layers: int) -> int:
    """Return the deterministic layer slot for one PPO minibatch."""
    if cursor < 0:
        raise ValueError("LayerwiseOPD round-robin cursor must be non-negative")
    if num_layers <= 0:
        raise ValueError("LayerwiseOPD round-robin requires at least one layer")
    return cursor % num_layers

def layerwise_opd_round_robin_slots_for_batch(
    *,
    batch_size: int,
    ppo_mini_batch_size: int,
    num_layers: int,
    start_cursor: int,
    device: torch.device | str | None = None,
) -> Tensor:
    """Assign one round-robin layer slot to every PPO minibatch in a batch."""
    if batch_size <= 0:
        raise ValueError("sample-one-layer batch size must be positive")
    if ppo_mini_batch_size <= 0 or batch_size % ppo_mini_batch_size != 0:
        raise ValueError(
            f"batch size {batch_size} must be divisible by PPO minibatch size {ppo_mini_batch_size}"
        )
    num_minibatches = batch_size // ppo_mini_batch_size
    minibatch_slots = torch.tensor(
        [
            layerwise_opd_round_robin_slot(start_cursor + offset, num_layers)
            for offset in range(num_minibatches)
        ],
        device=device,
        dtype=torch.long,
    )
    return minibatch_slots.repeat_interleave(ppo_mini_batch_size)

def direct_selected_logits(
    residuals: Tensor,
    *,
    token_ids: Tensor | None,
    final_norm: nn.Module,
    lm_head: nn.Module,
) -> Tensor:
    """Read selected-vocabulary logits directly from intermediate residuals.

    This is the no-transport control: it deliberately applies the ordinary final
    norm and unembedding to each selected intermediate activation, without
    Jacobian transport.  It returns ``[B, L, T, V_selected]``.
    """
    if residuals.dim() != 4:
        raise ValueError(f"expected residuals [B,L,T,D], got {tuple(residuals.shape)}")
    if not hasattr(lm_head, "weight"):
        raise ValueError("direct softmax alignment requires an lm_head weight")
    normalized = final_norm(residuals)
    weights = lm_head.weight if token_ids is None else lm_head.weight.index_select(
        0, token_ids.to(residuals.device, non_blocking=True)
    )
    weights = weights.to(normalized.dtype)
    bias = getattr(lm_head, "bias", None)
    if bias is not None and token_ids is not None:
        bias = bias.index_select(0, token_ids.to(residuals.device, non_blocking=True))
    if bias is not None:
        bias = bias.to(normalized.dtype)
    return F.linear(normalized, weights, bias).float()

def _unwrap_module(module: nn.Module) -> nn.Module:
    return getattr(module, "_fsdp_wrapped_module", module)

def _rms_norm_weight(final_norm: nn.Module) -> Tensor | None:
    for candidate in (_unwrap_module(final_norm), final_norm):
        weight = getattr(candidate, "weight", None)
        if isinstance(weight, Tensor):
            return weight
    return None

def _rms_norm_device(final_norm: nn.Module, fallback: torch.device) -> torch.device:
    """Device of the RMSNorm scale that actually multiplies activations.

    FSDP ``lm_head.weight`` is often a CPU FlatParam, so it is not a reliable
    compute-device signal.  Qwen2 RMSNorm mixes ``self.weight`` in ``forward``.
    """
    weight = _rms_norm_weight(final_norm)
    return weight.device if weight is not None else fallback

def _rms_norm_eps(final_norm: nn.Module) -> float:
    inner = _unwrap_module(final_norm)
    for name in ("variance_epsilon", "eps", "epsilon"):
        if hasattr(inner, name):
            return float(getattr(inner, name))
        if hasattr(final_norm, name):
            return float(getattr(final_norm, name))
    return 1e-6

def _use_host_readout(residuals: Tensor) -> bool:
    """Use CPU RMSNorm/unembedding only when residuals are already parked on CPU.

    AllBlocks teacher RM may ``.to("cpu")`` the stacked repr before readout.
    Three-layer jobs keep GPU residuals; do not treat ``requires_grad=False``
    (detached labels) as a reason to move them.
    """
    return residuals.device.type == "cpu"

def _apply_final_norm(final_norm: nn.Module, hidden: Tensor) -> Tensor:
    """RMSNorm on ``hidden``'s device; copy only the tiny scale tensor.

    Do not lift CPU-parked residuals onto CUDA ``self.weight`` (device mix) and
    do not run the teacher unembedding on GPU.
    """
    weight = _rms_norm_weight(final_norm)
    if weight is None:
        return final_norm(hidden)
    if weight.device == hidden.device:
        return final_norm(hidden)
    scale = weight.detach().to(device=hidden.device, dtype=torch.float32)
    x = hidden.float()
    variance = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + _rms_norm_eps(final_norm))
    return (scale * x).to(dtype=hidden.dtype)

def _aligned_residual_slice(
    residuals: Tensor,
    final_norm: nn.Module,
    ell: int,
    start: int,
    end: int,
    *,
    host_readout: bool = False,
) -> Tensor:
    slice_ = residuals[:, ell : ell + 1, start:end, :]
    if host_readout:
        if slice_.device.type != "cpu":
            slice_ = slice_.to("cpu")
        return slice_
    device = _rms_norm_device(final_norm, slice_.device)
    if slice_.device != device:
        slice_ = slice_.to(device, non_blocking=device.type == "cuda")
    return slice_

def _host_lm_head_weights(lm_head: nn.Module) -> tuple[Tensor, Tensor | None]:
    """CPU copy of the unembedding for host readout (never a CUDA dtype clone)."""
    inner = _unwrap_module(lm_head)
    weight = inner.weight if hasattr(inner, "weight") else lm_head.weight
    weight_host = weight.detach().to("cpu")
    if weight_host.device.type != "cpu":
        raise RuntimeError(
            f"host lm_head copy stayed on {weight_host.device}; refusing CUDA F.linear"
        )
    bias = getattr(inner, "bias", None)
    if bias is None:
        bias = getattr(lm_head, "bias", None)
    if bias is not None:
        bias = bias.detach().to("cpu")
    return weight_host, bias

def _lm_head_on_hidden(hidden: Tensor, lm_head: nn.Module) -> tuple[Tensor, Tensor, Tensor | None]:
    """Match activation device/dtype to the live unembedding without cloning it."""
    inner = _unwrap_module(lm_head)
    weight = inner.weight if hasattr(inner, "weight") else lm_head.weight
    if hidden.device != weight.device:
        hidden = hidden.to(weight.device)
    if hidden.dtype != weight.dtype:
        hidden = hidden.to(dtype=weight.dtype)
    bias = getattr(inner, "bias", None)
    if bias is None:
        bias = getattr(lm_head, "bias", None)
    if bias is not None and (bias.device != hidden.device or bias.dtype != hidden.dtype):
        bias = bias.to(device=hidden.device, dtype=hidden.dtype)
    return hidden, weight, bias

def _park_residuals_if_host(residuals: Tensor) -> Tensor:
    """No-op unless the caller already parked on CPU (AllBlocks RM)."""
    return residuals

def layerwise_log_probs_on_policy_topk(
    residuals: Tensor,
    policy_topk_ids: Tensor,
    *,
    final_norm: nn.Module,
    lm_head: nn.Module,
    token_chunk_size: int = 32,
    temperature: float = 1.0,
    detach_lm_head: bool = False,
) -> Tensor:
    """Evaluate intermediate readouts on the *final-policy* top-k support.

    ``policy_topk_ids`` is the student final next-token top-k support produced
    by the ordinary OPRD rollout.  We stream the full-vocabulary normalizer in
    token chunks, returning only ``[B, L, T, K]`` log-probabilities.  Thus a
    layerwise auxiliary can cover OPRD's last-2,000-token window without
    materializing a ``[B, L, T, V]`` tensor.
    """
    if residuals.dim() != 4:
        raise ValueError(f"expected residuals [B,L,T,D], got {tuple(residuals.shape)}")
    if policy_topk_ids.dim() != 3 or policy_topk_ids.shape[:2] != residuals.shape[:1] + residuals.shape[2:3]:
        raise ValueError(
            "policy_topk_ids must have [B,T,K] matching residuals [B,L,T,D], got "
            f"{tuple(policy_topk_ids.shape)} and {tuple(residuals.shape)}"
        )
    if token_chunk_size <= 0:
        raise ValueError("token_chunk_size must be positive")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if not hasattr(lm_head, "weight"):
        raise ValueError("LayerwiseOPD requires an lm_head weight")

    # Same layer×token stream as per-layer support. If residuals are still on
    # CUDA (7/13/19), RMSNorm stays on GPU. If AllBlocks parked them on CPU,
    # ``_apply_final_norm`` copies only the scale — never ``final_norm(cpu)``
    # against CUDA ``self.weight``.
    from torch.utils.checkpoint import checkpoint

    num_layers = residuals.size(1)
    host_readout = _use_host_readout(residuals)
    ids = policy_topk_ids.to(dtype=torch.long)
    token_chunks = []
    return_device = (
        torch.device("cpu") if host_readout else _rms_norm_device(final_norm, residuals.device)
    )
    host_weight = host_bias = None
    if host_readout:
        host_weight, host_bias = _host_lm_head_weights(lm_head)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def read_one(hidden, weight, head_bias, gather_ids):
        logits = F.linear(hidden, weight, head_bias).float() / temperature
        log_norm = torch.logsumexp(logits, dim=-1, keepdim=True)
        return logits.gather(-1, gather_ids) - log_norm

    for start in range(0, residuals.size(2), token_chunk_size):
        end = min(start + token_chunk_size, residuals.size(2))
        layer_chunks = []
        gather_ids = ids[:, start:end].unsqueeze(1)
        for ell in range(num_layers):
            hidden = _apply_final_norm(
                final_norm,
                _aligned_residual_slice(
                    residuals, final_norm, ell, start, end, host_readout=host_readout
                ),
            )
            if host_weight is not None:
                if hidden.device.type != "cpu":
                    raise RuntimeError(
                        f"host readout hidden is on {hidden.device}; refusing CUDA F.linear"
                    )
                hidden = hidden.detach().to(dtype=host_weight.dtype)
                w, b = host_weight, host_bias
            else:
                hidden, w, b = _lm_head_on_hidden(hidden, lm_head)
            if detach_lm_head:
                # Preserve the gradient into the intermediate hidden state,
                # but exclude this auxiliary readout from LM-head gradients.
                # The separate final-policy OPD path remains fully trainable.
                w = w.detach()
                b = b.detach() if b is not None else None
            if w.device.type == "cuda" and host_readout:
                raise RuntimeError("host readout still using CUDA lm_head")
            gather = gather_ids.to(device=hidden.device)
            if torch.is_grad_enabled() and not host_readout:
                selected = checkpoint(read_one, hidden, w, b, gather, use_reentrant=False)
            else:
                selected = read_one(hidden, w, b, gather)
            if not torch.is_grad_enabled():
                selected = selected.to("cpu")
            layer_chunks.append(selected)
            del hidden, selected
        token_chunks.append(torch.cat(layer_chunks, dim=1))
    out = torch.cat(token_chunks, dim=2)
    if out.device != return_device:
        out = out.to(device=return_device, dtype=torch.float32)
    return out

def layerwise_topk_log_probs(
    residuals: Tensor,
    *,
    top_k: int,
    final_norm: nn.Module,
    lm_head: nn.Module,
    token_chunk_size: int = 32,
    temperature: float = 1.0,
) -> tuple[Tensor, Tensor]:
    """Return each intermediate readout's own top-k ids and full-vocab log-probs.

    The vocabulary projection is streamed over token chunks, so this never
    materializes a ``[B, L, T, V]`` tensor.  Returned ids/log-probs both have
    shape ``[B, L, T, K]``.  Top-k ids are intentionally non-differentiable;
    callers freeze them at the rollout-policy snapshot before teacher labels
    and PPO updates are computed.
    """
    if residuals.dim() != 4:
        raise ValueError(f"expected residuals [B,L,T,D], got {tuple(residuals.shape)}")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if token_chunk_size <= 0:
        raise ValueError("token_chunk_size must be positive")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if not hasattr(lm_head, "weight"):
        raise ValueError("LayerwiseOPD requires an lm_head weight")

    # Stream over layers and tokens — AllBlocks self-support otherwise builds
    # [B, L, C, V] logits for L≈27 in one shot (same peak that OOMs RM readout).
    num_layers = residuals.size(1)
    residuals = _park_residuals_if_host(residuals)
    host_readout = _use_host_readout(residuals)
    ids_token_chunks, log_prob_token_chunks = [], []
    return_device = (
        torch.device("cpu") if host_readout else _rms_norm_device(final_norm, residuals.device)
    )
    host_weight = host_bias = None
    if host_readout:
        host_weight, host_bias = _host_lm_head_weights(lm_head)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    for start in range(0, residuals.size(2), token_chunk_size):
        end = min(start + token_chunk_size, residuals.size(2))
        ids_layers, logp_layers = [], []
        for ell in range(num_layers):
            hidden = _apply_final_norm(
                final_norm,
                _aligned_residual_slice(
                    residuals, final_norm, ell, start, end, host_readout=host_readout
                ),
            )
            if host_weight is not None:
                if hidden.device.type != "cpu":
                    raise RuntimeError(
                        f"host readout hidden is on {hidden.device}; refusing CUDA F.linear"
                    )
                hidden = hidden.detach().to(dtype=host_weight.dtype)
                w, b = host_weight, host_bias
            else:
                hidden, w, b = _lm_head_on_hidden(hidden, lm_head)
            if w.device.type == "cuda" and host_readout:
                raise RuntimeError("host readout still using CUDA lm_head")
            logits = F.linear(hidden, w, b).float() / temperature
            log_norm = torch.logsumexp(logits, dim=-1, keepdim=True)
            top_values, top_ids = logits.topk(top_k, dim=-1)
            if not torch.is_grad_enabled():
                ids_layers.append(top_ids.detach().to("cpu"))
                logp_layers.append((top_values - log_norm).to("cpu"))
            else:
                ids_layers.append(top_ids.detach())
                logp_layers.append(top_values - log_norm)
            del hidden, logits, log_norm, top_values, top_ids
        ids_token_chunks.append(torch.cat(ids_layers, dim=1))
        log_prob_token_chunks.append(torch.cat(logp_layers, dim=1))
    ids = torch.cat(ids_token_chunks, dim=2)
    logp = torch.cat(log_prob_token_chunks, dim=2)
    if ids.device != return_device:
        ids = ids.to(device=return_device)
        logp = logp.to(device=return_device, dtype=torch.float32)
    return ids, logp

def layerwise_log_probs_on_per_layer_topk(
    residuals: Tensor,
    layerwise_topk_ids: Tensor,
    *,
    final_norm: nn.Module,
    lm_head: nn.Module,
    token_chunk_size: int = 32,
    temperature: float = 1.0,
) -> Tensor:
    """Evaluate readouts on frozen per-layer student top-k support.

    ``layerwise_topk_ids`` must be ``[B, L, T, K]`` and is normally computed
    from the rollout-policy student before teacher labels are generated.
    Complete-vocabulary normalisation is retained exactly as in
    :func:`layerwise_log_probs_on_policy_topk`.
    """
    from torch.utils.checkpoint import checkpoint

    if residuals.dim() != 4:
        raise ValueError(f"expected residuals [B,L,T,D], got {tuple(residuals.shape)}")
    expected_prefix = residuals.shape[:3]
    if layerwise_topk_ids.dim() != 4 or tuple(layerwise_topk_ids.shape[:3]) != tuple(expected_prefix):
        raise ValueError(
            "layerwise_topk_ids must be [B,L,T,K] matching residuals [B,L,T,D], got "
            f"{tuple(layerwise_topk_ids.shape)} and {tuple(residuals.shape)}"
        )
    if token_chunk_size <= 0:
        raise ValueError("token_chunk_size must be positive")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if not hasattr(lm_head, "weight"):
        raise ValueError("LayerwiseOPD requires an lm_head weight")

    # Stream over layers *and* token chunks so AllBlocks (L≈27) never materializes
    # a full [B, L, C, V] logits tensor. Detached residuals (teacher RM labels)
    # stay on CPU for RMSNorm + unembedding; do not lift onto CUDA self.weight.
    num_layers = residuals.size(1)
    residuals = _park_residuals_if_host(residuals)
    host_readout = _use_host_readout(residuals)
    ids = layerwise_topk_ids.to(dtype=torch.long)
    token_chunks = []
    return_device = (
        torch.device("cpu") if host_readout else _rms_norm_device(final_norm, residuals.device)
    )
    host_weight = host_bias = None
    if host_readout:
        host_weight, host_bias = _host_lm_head_weights(lm_head)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def read_one(hidden, weight, bias, gather_ids):
        logits = F.linear(hidden, weight, bias).float() / temperature
        return logits.gather(-1, gather_ids) - torch.logsumexp(logits, dim=-1, keepdim=True)

    for start in range(0, residuals.size(2), token_chunk_size):
        end = min(start + token_chunk_size, residuals.size(2))
        layer_chunks = []
        for ell in range(num_layers):
            hidden = _apply_final_norm(
                final_norm,
                _aligned_residual_slice(
                    residuals, final_norm, ell, start, end, host_readout=host_readout
                ),
            )
            if host_weight is not None:
                if hidden.device.type != "cpu":
                    raise RuntimeError(
                        f"host readout hidden is on {hidden.device}; refusing CUDA F.linear"
                    )
                hidden = hidden.detach().to(dtype=host_weight.dtype)
                w, b = host_weight, host_bias
            else:
                hidden, w, b = _lm_head_on_hidden(hidden, lm_head)
            if w.device.type == "cuda" and host_readout:
                raise RuntimeError("host readout still using CUDA lm_head")
            gather_ids = ids[:, ell : ell + 1, start:end].to(device=hidden.device)
            # Recompute vocabulary logits during backward as in the shared-support readout.
            if torch.is_grad_enabled() and not host_readout:
                selected = checkpoint(read_one, hidden, w, b, gather_ids, use_reentrant=False)
            else:
                selected = read_one(hidden, w, b, gather_ids)
            if not torch.is_grad_enabled():
                selected = selected.to("cpu")
            layer_chunks.append(selected)
            del hidden, selected, gather_ids
        token_chunks.append(torch.cat(layer_chunks, dim=1))
    out = torch.cat(token_chunks, dim=2)
    if out.device != return_device:
        out = out.to(device=return_device, dtype=torch.float32)
    return out

def _accumulate_masked_kl_chunk(
    teacher_logits_chunk: Tensor,
    student_logits_chunk: Tensor,
    weights_chunk: Tensor,
    *,
    temperature: float,
) -> tuple[Tensor, Tensor]:
    """Return ``(weighted_kl_sum, weighted_teacher_entropy_sum)`` for one token chunk."""
    teacher_log_probs = F.log_softmax(teacher_logits_chunk.float() / temperature, dim=-1)
    student_log_probs = F.log_softmax(student_logits_chunk.float() / temperature, dim=-1)
    teacher_probs = teacher_log_probs.exp()
    token_kl = (teacher_probs * (teacher_log_probs - student_log_probs)).sum(dim=-1)
    entropy = -(teacher_probs * teacher_log_probs).sum(dim=-1)
    return token_kl.mul(weights_chunk).sum(), entropy.mul(weights_chunk).sum()

def masked_distribution_kl(
    teacher_logits: Tensor,
    student_logits: Tensor,
    position_mask: Tensor,
    *,
    temperature: float,
    token_chunk_size: int = 32,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Return ``T^2 KL(teacher || student)`` over selected response positions.

    Softmax / KL are streamed over the token axis in chunks of ``token_chunk_size``
    so a ``last_k=2000`` full-vocabulary objective does not materialize a second
    full ``[B,L,T,V]`` float32 probability tensor.  The scalar loss is identical
    to the unchunked reduction.
    """
    if temperature <= 0:
        raise ValueError("distribution temperature must be positive")
    if token_chunk_size <= 0:
        raise ValueError("token_chunk_size must be positive")
    if teacher_logits.shape != student_logits.shape or teacher_logits.dim() != 4:
        raise ValueError(
            "teacher/student logits must have the same [B,L,T,V] shape, got "
            f"{tuple(teacher_logits.shape)} and {tuple(student_logits.shape)}"
        )
    if position_mask.shape != teacher_logits.shape[:1] + teacher_logits.shape[2:3]:
        raise ValueError(
            f"position mask {tuple(position_mask.shape)} does not match logits {tuple(teacher_logits.shape)}"
        )
    num_layers = teacher_logits.size(1)
    weights = position_mask.to(dtype=torch.float32, device=student_logits.device).unsqueeze(1)
    denominator = weights.sum() * num_layers
    if denominator.item() == 0:
        raise ValueError("distribution position mask selects no valid response tokens")

    kl_sum = student_logits.new_zeros(())
    entropy_sum = student_logits.new_zeros(())
    seq_len = teacher_logits.size(2)
    for start in range(0, seq_len, token_chunk_size):
        end = min(start + token_chunk_size, seq_len)
        teacher_chunk = teacher_logits[:, :, start:end]
        if teacher_chunk.device != student_logits.device:
            teacher_chunk = teacher_chunk.to(device=student_logits.device, non_blocking=True)
        chunk_kl, chunk_entropy = _accumulate_masked_kl_chunk(
            teacher_chunk,
            student_logits[:, :, start:end],
            weights[:, :, start:end],
            temperature=temperature,
        )
        kl_sum = kl_sum + chunk_kl
        entropy_sum = entropy_sum + chunk_entropy

    loss = kl_sum / denominator * (temperature**2)
    metrics = {
        "distribution/valid_tokens": position_mask.sum().detach(),
        "distribution/mean_kl": loss.detach(),
        "distribution/teacher_entropy": (entropy_sum / denominator).detach(),
    }
    return loss, metrics

def masked_direct_softmax_kl(
    teacher_logits: Tensor,
    student_logits: Tensor,
    position_mask: Tensor,
    *,
    temperature: float,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Direct distribution KL with direct_softmax metric names."""
    loss, metrics = masked_distribution_kl(teacher_logits, student_logits, position_mask, temperature=temperature)
    return loss, {key.replace("distribution/", "direct_softmax/"): value for key, value in metrics.items()}

def masked_layerwise_opd_policy_losses_from_log_probs(
    teacher_candidate_log_probs: Tensor,
    student_candidate_log_probs: Tensor,
    position_mask: Tensor,
    domain_is_code: Tensor | None = None,
) -> Tensor:
    """Per-layer OPD score-function auxiliaries on final-policy top-k support."""
    if teacher_candidate_log_probs.shape != student_candidate_log_probs.shape:
        raise ValueError("teacher/student layerwise candidate log-probs must share a shape")
    if student_candidate_log_probs.dim() != 4:
        raise ValueError("layerwise candidate log-probs must have [B,L,T,K] shape")
    if position_mask.shape != student_candidate_log_probs.shape[:1] + student_candidate_log_probs.shape[2:3]:
        raise ValueError("position mask must have [B,T] shape")

    weights = F.softmax(student_candidate_log_probs.detach(), dim=-1)
    score_coeff = (
        weights * (student_candidate_log_probs.detach() - teacher_candidate_log_probs.detach())
    ).detach()
    per_layer_token_loss = (score_coeff * student_candidate_log_probs).sum(dim=-1)
    mask = position_mask.to(per_layer_token_loss.dtype).unsqueeze(1)
    if domain_is_code is not None:
        from verl.trainer.ppo.core_algos import agg_loss_domain_equal_token_mean

        layer_losses = []
        token_mask = position_mask.to(per_layer_token_loss.dtype)
        for layer_idx in range(per_layer_token_loss.size(1)):
            layer_losses.append(
                agg_loss_domain_equal_token_mean(
                    per_layer_token_loss[:, layer_idx, :],
                    token_mask,
                    domain_is_code,
                )
            )
        return torch.stack(layer_losses)

    denominator = mask.sum()
    if denominator.item() == 0:
        raise ValueError("LayerwiseOPD position mask selects no valid response tokens")
    return (per_layer_token_loss * mask).sum(dim=(0, 2)) / denominator

def masked_layerwise_transition_opd_policy_losses_from_log_probs(
    teacher_layer_log_probs: Tensor,
    student_layer_log_probs: Tensor,
    teacher_final_log_probs: Tensor,
    student_final_log_probs: Tensor,
    position_mask: Tensor,
    *,
    delta_align: bool = False,
    reverse_transition_kl: bool = False,
    diagnostics: dict | None = None,
    weight_only: bool = False,
    center_only: bool = False,
) -> Tensor:
    """Score-function OPD losses on depth transitions.

    The intermediate and final readouts must use the same candidate support.
    Each returned loss supervises one transition ``7->13``, ``13->19``, ...
    rather than matching an absolute layer distribution.
    """
    if teacher_layer_log_probs.shape != student_layer_log_probs.shape:
        raise ValueError("teacher/student transition layer log-probs must share a shape")
    if teacher_layer_log_probs.dim() != 4:
        raise ValueError("transition layer log-probs must have [B,L,T,K] shape")
    expected_final = teacher_layer_log_probs.shape[:1] + teacher_layer_log_probs.shape[2:]
    if teacher_final_log_probs.shape != expected_final or student_final_log_probs.shape != expected_final:
        raise ValueError("final transition log-probs must have [B,T,K] shape matching layer terms")
    if position_mask.shape != teacher_layer_log_probs.shape[:1] + teacher_layer_log_probs.shape[2:3]:
        raise ValueError("position mask must have [B,T] shape")

    teacher_path = torch.cat([teacher_layer_log_probs, teacher_final_log_probs.unsqueeze(1)], dim=1)
    student_path = torch.cat([student_layer_log_probs, student_final_log_probs.unsqueeze(1)], dim=1)
    teacher_delta = (teacher_path[:, 1:] - teacher_path[:, :-1]).detach()
    student_delta = student_path[:, 1:] - student_path[:, :-1]

    if weight_only and center_only:
        raise ValueError("weight_only and center_only are mutually exclusive")
    if weight_only:
        weights = F.softmax(student_delta.detach(), dim=-1)
        score_coeff = (weights * (student_delta.detach() - teacher_delta)).detach()
        if diagnostics is not None:
            diagnostics["actor/weight_only_enabled"] = 1.0
    elif center_only:
        weights = F.softmax(student_path[:, 1:].detach(), dim=-1)
        q_s = F.softmax(student_delta.detach(), dim=-1)
        reward = teacher_delta - student_delta.detach()
        baseline = (q_s * reward).sum(dim=-1, keepdim=True)
        score_coeff = -(weights * (reward - baseline)).detach()
        if diagnostics is not None:
            diagnostics["actor/center_only_enabled"] = 1.0
    elif reverse_transition_kl:
        if delta_align:
            raise ValueError("reverse transition KL cannot be combined with delta alignment")
        # Both weights and centered rewards are frozen score coefficients.
        # dL/d(delta_S) = -q_S * (R - E_qS[R]) = d KL(q_S || q_T)/d(delta_S).
        weights = F.softmax(student_delta.detach(), dim=-1)
        teacher_weights = F.softmax(teacher_delta, dim=-1)
        reward = teacher_delta - student_delta.detach()
        baseline = (weights * reward).sum(dim=-1, keepdim=True)
        centered_reward = reward - baseline
        score_coeff = -(weights * centered_reward).detach()
        for name, value in (("q_s", weights), ("q_t", teacher_weights),
                            ("baseline", baseline), ("centered_reward", centered_reward)):
            if not torch.isfinite(value).all():
                raise FloatingPointError(f"nonfinite reverse transition KL {name}")
            if diagnostics is not None:
                diagnostics[f"actor/reverse_transition_kl_{name}_finite"] = 1.0
        if diagnostics is not None:
            diagnostics["actor/reverse_transition_kl_enabled"] = 1.0
    else:
        # Preserve the historical destination-weighted surrogate exactly.
        weights = F.softmax(student_path[:, 1:].detach(), dim=-1)
        score_coeff = (weights * (student_delta.detach() - teacher_delta)).detach()
    per_transition_token_loss = (score_coeff * student_delta).sum(dim=-1)
    if delta_align:
        from verl.utils.depth_delta_align import transition_alignment_weights
        routing = transition_alignment_weights(teacher_delta, student_delta)
        # Caller averages L returned terms: preserve the original loss scale.
        per_transition_token_loss = per_transition_token_loss * routing * routing.shape[1]
    mask = position_mask.to(per_transition_token_loss.dtype).unsqueeze(1)
    denominator = mask.sum()
    if denominator.item() == 0:
        raise ValueError("transition OPD position mask selects no valid response tokens")
    return (per_transition_token_loss * mask).sum(dim=(0, 2)) / denominator

def final_teacher_log_probs_as_layerwise_targets(
    teacher_final_candidate_log_probs: Tensor,
    response_mask: Tensor,
    *,
    positions: str,
    last_k: int,
    first_k: int,
    num_layers: int,
) -> Tensor:
    """Broadcast final-teacher OPD labels to intermediate student readouts.

    Inputs are the ordinary final-teacher log probabilities evaluated on the
    frozen final-student support.  This changes only the teacher target used by
    LayerwiseOPD; support, student readout, and final OPD remain unchanged.
    """
    if teacher_final_candidate_log_probs.dim() != 3:
        raise ValueError("final teacher candidate log-probs must have [B,T,K] shape")
    if response_mask.shape != teacher_final_candidate_log_probs.shape[:2]:
        raise ValueError("response_mask must match final teacher [B,T,K]")
    if num_layers <= 0:
        raise ValueError("num_layers must be positive")
    from verl.utils.rep_distillation import compact_response_repr_by_positions

    compact, _ = compact_response_repr_by_positions(
        teacher_final_candidate_log_probs,
        response_mask,
        positions,
        last_k,
        first_k,
    )
    return compact.unsqueeze(1).expand(-1, num_layers, -1, -1)

def layerwise_opd_candidate_distribution_diagnostics(
    teacher_candidate_log_probs: Tensor,
    student_candidate_log_probs: Tensor,
    position_mask: Tensor,
) -> dict[str, Tensor]:
    """Return per-layer diagnostics on the shared candidate support.

    These values are detached observational statistics and are never part of
    the training objective. ``candidate_kl_contrib`` is the teacher-weighted
    contribution on the retained candidates, not a full-vocabulary KL; it may
    therefore be negative when omitted vocabulary mass differs.
    """
    if teacher_candidate_log_probs.shape != student_candidate_log_probs.shape:
        raise ValueError("teacher/student layerwise candidate log-probs must share a shape")
    if student_candidate_log_probs.dim() != 4:
        raise ValueError("layerwise candidate log-probs must have [B,L,T,K] shape")
    if position_mask.shape != student_candidate_log_probs.shape[:1] + student_candidate_log_probs.shape[2:3]:
        raise ValueError("position mask must have [B,T] shape")

    mask = position_mask.to(student_candidate_log_probs.dtype).unsqueeze(1).unsqueeze(-1)
    token_denominator = mask.sum()
    if token_denominator.item() == 0:
        raise ValueError("LayerwiseOPD position mask selects no valid response tokens")

    teacher_probs = teacher_candidate_log_probs.detach().exp()
    student_probs = student_candidate_log_probs.detach().exp()
    normalized_student = torch.softmax(student_candidate_log_probs.detach(), dim=-1)
    candidate_entropy = -(normalized_student * normalized_student.clamp_min(1e-12).log()).sum(dim=-1)
    token_mask = mask.squeeze(-1)
    return {
        "teacher_candidate_mass": (teacher_probs * mask).sum(dim=(0, 2, 3)) / token_denominator,
        "student_candidate_mass": (student_probs * mask).sum(dim=(0, 2, 3)) / token_denominator,
        "candidate_kl_contrib": (
            teacher_probs * (teacher_candidate_log_probs.detach() - student_candidate_log_probs.detach()) * mask
        ).sum(dim=(0, 2, 3))
        / token_denominator,
        "mean_abs_logprob_gap": (
            (teacher_candidate_log_probs.detach() - student_candidate_log_probs.detach()).abs() * mask
        ).sum(dim=(0, 2, 3))
        / (token_denominator * student_candidate_log_probs.size(-1)),
        "student_candidate_entropy": (candidate_entropy * token_mask).sum(dim=(0, 2)) / token_denominator,
    }

def should_run_layerwise_opd_diagnostics(*, enabled: bool, interval: int, global_step: int) -> bool:
    """Gate diagnostic-only work on the authoritative global training step."""
    if interval <= 0:
        raise ValueError("layerwise_opd_diagnostics_interval must be positive")
    if not enabled:
        return False
    if global_step < 0:
        raise ValueError("layerwise_opd_diagnostics requires meta_info['global_steps']")
    return global_step % interval == 0

def aggregate_final_and_layerwise_opd_loss(
    final_policy_loss: Tensor,
    layerwise_loss: Tensor,
    *,
    num_intermediate_layers: int,
    intermediate_layer_coef: float = 1.0,
    aggregation: str = "equal_weight",
) -> Tensor:
    """Combine a final OPD term and the mean intermediate OPD loss.

    ``layerwise_loss`` is already the mean of one OPD loss for each selected
    intermediate layer.  Consequently, with ``intermediate_layer_coef=1`` the
    returned objective is

    ``(L_final + sum_l L_l) / (1 + num_intermediate_layers)``.

    With ``aggregation="equal_weight"``, the optional coefficient scales every
    intermediate layer *individually*.  ``aggregation="legacy_additive"``
    restores the historical LayerwiseOPD+OPD objective
    ``L_final + coef * mean_l(L_l)``.
    """
    if num_intermediate_layers <= 0:
        raise ValueError("num_intermediate_layers must be positive")
    if intermediate_layer_coef < 0:
        raise ValueError("intermediate_layer_coef must be non-negative")
    if final_policy_loss.shape != layerwise_loss.shape:
        raise ValueError("final_policy_loss and layerwise_loss must have matching shapes")
    aggregation = str(aggregation).strip().lower()
    if aggregation == "legacy_additive":
        return final_policy_loss + intermediate_layer_coef * layerwise_loss
    if aggregation != "equal_weight":
        raise ValueError(
            f"unknown layerwise OPD aggregation={aggregation!r}; "
            "expected 'equal_weight' or 'legacy_additive'"
        )

    total_intermediate_weight = intermediate_layer_coef * num_intermediate_layers
    return (final_policy_loss + layerwise_loss * total_intermediate_weight) / (1.0 + total_intermediate_weight)


def readout_selected_logits_from_residuals(
    residuals: Tensor,
    *,
    final_norm: nn.Module,
    lm_head: nn.Module,
    token_ids: Tensor | None = None,
) -> Tensor:
    """Apply final Norm + LM-head to transported ``[B,L,T,D]`` residuals."""
    if residuals.dim() != 4:
        raise ValueError(f"expected residuals [B,L,T,D], got {tuple(residuals.shape)}")
    if not hasattr(lm_head, "weight"):
        raise ValueError("Readout requires an lm_head with a weight tensor")
    outputs = []
    for offset in range(residuals.size(1)):
        normalized = final_norm(residuals[:, offset])
        weights = lm_head.weight if token_ids is None else lm_head.weight.index_select(
            0, token_ids.to(residuals.device, non_blocking=True)
        )
        weights = weights.to(normalized.dtype)
        bias = getattr(lm_head, "bias", None)
        if bias is not None and token_ids is not None:
            bias = bias.index_select(0, token_ids.to(residuals.device, non_blocking=True))
        if bias is not None:
            bias = bias.to(normalized.dtype)
        outputs.append(F.linear(normalized, weights, bias).float())
    return torch.stack(outputs, dim=1)


def masked_layerwise_opd_policy_loss(
    teacher_logits: Tensor,
    student_logits: Tensor,
    position_mask: Tensor,
    *,
    top_k: int,
    temperature: float,
) -> Tensor:
    """Student-top-k, score-function-style OPD objective on intermediate readouts.

    The teacher/student logits are normalized over their complete shared
    vocabulary, but the detached pseudo-advantage is constructed only on the
    student's top-k support.  This mirrors the existing ``only_stu`` OPD
    update while treating each selected intermediate readout as a pseudo-policy.
    """
    if temperature <= 0:
        raise ValueError("Layerwise OPD temperature must be positive")
    if top_k <= 0 or top_k > student_logits.size(-1):
        raise ValueError(f"Layerwise OPD top_k must be in [1, {student_logits.size(-1)}], got {top_k}")
    if teacher_logits.shape != student_logits.shape or teacher_logits.dim() != 4:
        raise ValueError("teacher/student logits must share [B,L,T,V] shape")
    if position_mask.shape != student_logits.shape[:1] + student_logits.shape[2:3]:
        raise ValueError("position mask must have shape [B,T]")

    student_log_probs = F.log_softmax(student_logits.float() / temperature, dim=-1)
    teacher_log_probs = F.log_softmax(teacher_logits.float() / temperature, dim=-1)
    candidate_ids = student_logits.topk(top_k, dim=-1).indices
    student_candidate_log_probs = student_log_probs.gather(-1, candidate_ids)
    teacher_candidate_log_probs = teacher_log_probs.gather(-1, candidate_ids)

    # This is the detached only_stu OPD pseudo-reward: -w_S(log p_S-log p_T).
    # The loss below is -A * log p_S, so gradients enter only through the final
    # score term, rather than differentiating through the pseudo-advantage.
    weights = F.softmax(student_candidate_log_probs.detach(), dim=-1)
    score_coeff = (weights * (student_candidate_log_probs.detach() - teacher_candidate_log_probs.detach())).detach()
    per_layer_token_loss = (score_coeff * student_candidate_log_probs).sum(dim=-1)
    mask = position_mask.to(per_layer_token_loss.dtype).unsqueeze(1)
    denominator = mask.sum() * per_layer_token_loss.size(1)
    if denominator.item() == 0:
        raise ValueError("Layerwise OPD position mask selects no valid response tokens")
    return (per_layer_token_loss * mask).sum() / denominator


def masked_layerwise_opd_policy_loss_from_log_probs(
    teacher_candidate_log_probs: Tensor,
    student_candidate_log_probs: Tensor,
    position_mask: Tensor,
) -> Tensor:
    """Mean OPD score-function auxiliary on final-policy top-k support."""
    return masked_layerwise_opd_policy_losses_from_log_probs(
        teacher_candidate_log_probs,
        student_candidate_log_probs,
        position_mask,
    ).mean()
