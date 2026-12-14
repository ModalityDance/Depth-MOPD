# Copyright 2026 MOPD-Layerwise contributors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
"""Exact final-policy KL(S||T), streamed over response prediction positions."""
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def final_prediction_hidden(model, inputs):
    # The HF decoder output has already passed the final norm. Avoid computing
    # logits for the entire padded sequence and do not normalize hidden twice.
    with torch.autocast(device_type=inputs['input_ids'].device.type, dtype=torch.bfloat16):
        output = model(input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'],
                       position_ids=inputs['position_ids'], use_cache=False,
                       output_hidden_states=True, logits_to_keep=1)
    width = inputs['response_mask'].shape[1]
    return output.hidden_states[-1][:, -width - 1:-1]


def reverse_kl_loss(student, teacher, student_head, teacher_heads, teacher_index, mask,
                    chunk_size=32):
    """Token mean with exact gradients through student probabilities AND logp.

    Teacher hidden/head are frozen. Chunk size is a memory setting, never a
    token-coverage cap. Checkpoint recomputation avoids retaining [B,T,V].
    """
    if chunk_size <= 0:
        raise ValueError('chunk_size must be positive')
    valid = mask.bool()
    if not valid.any():
        raise ValueError('Empty full-vocabulary response mask')
    if len(teacher_index) != student.shape[0]:
        raise ValueError('Teacher route must have one index per sequence')
    routes = teacher_index[:, None].expand_as(mask)[valid]
    if ((routes < 0) | (routes >= len(teacher_heads))).any():
        raise ValueError('Invalid teacher route')
    sh = student[valid].float()
    th = teacher.detach()[valid].float()
    # Own the differentiable head copy across FSDP reshard and recomputation.
    sw = student_head.to(dtype=torch.float32, copy=True)
    total = sh.new_zeros(())

    def block(s, t, weight, frozen_weight):
        sl = F.log_softmax(F.linear(s, weight), dim=-1)
        with torch.no_grad():
            tl = F.log_softmax(F.linear(t, frozen_weight.detach().float()), dim=-1)
        return (sl.exp() * (sl - tl)).sum()

    for route, head in enumerate(teacher_heads):
        rows = (routes == route).nonzero(as_tuple=True)[0]
        for start in range(0, rows.numel(), chunk_size):
            idx = rows[start:start + chunk_size]
            total = total + checkpoint(block, sh[idx], th[idx], sw, head,
                                       use_reentrant=False)
    return total / sh.shape[0]
