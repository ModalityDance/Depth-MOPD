"""Full-vocabulary ExpertAlign cosine routing and exact reverse KL.

All vocabulary coordinates participate in routing and supervision. Teacher
log-probabilities are geometrically mixed, matching the existing EA target;
the mixture is not renormalized. No retained teacher gives zero signal.
"""
from contextlib import nullcontext
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from verl.utils.expertalign_router import expertalign_route_log_probs


def capture_prediction_readouts(model, inputs, layers=(), last_k=2000):
    """Final normalized states + selected normalized block states, shifted once.

    Forward hooks retain only the requested compact block outputs, avoiding an
    all-layer hidden-state tuple. No full-sequence vocabulary logits are built.
    """
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from verl.utils.layerwise_opd import resolve_decoder_blocks, resolve_final_norm_and_lm_head
    from verl.utils.rep_distillation import compact_response_repr_by_positions
    norm, _ = resolve_final_norm_and_lm_head(model)
    width = inputs['response_mask'].shape[1]
    captures, handles = {}, []

    def block_hook(slot):
        def hook(module, args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            response = hidden[:, -width - 1:-1]
            captures[slot] = compact_response_repr_by_positions(
                response, inputs['response_mask'], 'last_k', last_k, last_k)[0]
        return hook

    blocks = resolve_decoder_blocks(model)
    for slot, layer in enumerate(layers):
        handles.append(blocks[layer].register_forward_hook(block_hook(slot)))
    try:
        with torch.autocast(device_type=inputs['input_ids'].device.type, dtype=torch.bfloat16,
                            enabled=inputs['input_ids'].device.type == 'cuda'):
            output = model(input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'],
                  position_ids=inputs['position_ids'], use_cache=False,
                  # Keep the root FSDP output in the autograd graph.  A
                  # tensor captured only by an intermediate norm hook does
                  # not receive FSDP's pre-backward state transition.
                  output_hidden_states=True, logits_to_keep=1)
            captures['final'] = output.hidden_states[-1][:, -width - 1:-1]
    finally:
        for handle in handles:
            handle.remove()
    fsdp_context = FSDP.summon_full_params(model, recurse=False, writeback=False) if isinstance(model, FSDP) else nullcontext()
    with fsdp_context:
        middle = torch.stack([norm(captures[i]) for i in range(len(layers))], 1) if layers else None
    return captures['final'], middle


def routed_reverse_kl(student, teachers, base, student_head, teacher_heads, base_head, mask,
                      *, route_student=None, route_head=None, chunk_size=32, epsilon=1e-6):
    """Checkpointed position streaming; frozen route, teachers and base.

    Final routing uses the pre-update student hidden/head snapshot. Independent
    intermediate routing uses detached current-layer student readouts. The
    denominator includes all mask positions, including skipped routes.
    """
    if chunk_size < 1 or teachers.shape[0] != len(teacher_heads):
        raise ValueError('Invalid chunk size or teacher count')
    valid = mask.bool()
    if not valid.any():
        raise ValueError('Empty ExpertAlign mask')
    device = student.device
    ids = valid.nonzero(as_tuple=True)
    cpu_ids = tuple(x.cpu() for x in ids)
    s = student[ids].float()
    t = teachers.detach()[:, *cpu_ids] if teachers.device.type == 'cpu' else teachers.detach()[:, *ids]
    b = base.detach()[cpu_ids] if base.device.type == 'cpu' else base.detach()[ids]
    rs = student.detach() if route_student is None else route_student.detach()
    rs = rs[cpu_ids] if rs.device.type == 'cpu' else rs[ids]
    sw = student_head.to(dtype=torch.float32, copy=True)
    rw = student_head.detach() if route_head is None else route_head.detach()
    all_weights = student.new_zeros((*mask.shape, len(teacher_heads)), dtype=torch.float32)
    total = s.new_zeros(())

    def block(sh, th, bh, old_sh, weight, old_weight):
        with torch.no_grad():
            tl = torch.stack([F.log_softmax(F.linear(th[i].to(device=device, dtype=torch.float32), h.detach().float()), -1)
                              for i, h in enumerate(teacher_heads)])
            bl = F.log_softmax(F.linear(bh.to(device=device, dtype=torch.float32), base_head.detach().float()), -1)
            old_sl = F.log_softmax(F.linear(old_sh.to(device=device, dtype=torch.float32), old_weight.float()), -1)
            target, weights, _, _ = expertalign_route_log_probs(
                old_sl.unsqueeze(0), tl.unsqueeze(1), bl.unsqueeze(0), alignment_epsilon=epsilon)
            target, weights = target.squeeze(0), weights.squeeze(1).movedim(0, -1)
            retained = weights.sum(-1) > 0
        sl = F.log_softmax(F.linear(sh, weight), -1)
        loss = ((sl.exp() * (sl - target)).sum(-1) * retained).sum()
        return loss, weights

    for start in range(0, s.shape[0], chunk_size):
        end = start + chunk_size
        value, weights = checkpoint(block, s[start:end], t[:, start:end], b[start:end], rs[start:end],
                                    sw, rw, use_reentrant=False)
        total = total + value
        selected = tuple(x[start:end] for x in ids)
        all_weights[selected] = weights.detach()
    return total / valid.sum(), all_weights


def resolve_layerwise_layers(settings):
    """Resolve the same ordered readouts on the teacher and actor."""
    if not settings.get('expertalign_full_vocab_layerwise', False):
        return []
    if not settings.get('layerwise_opd_dynamic_selection', False):
        return [23, 24, 25]
    from verl.utils.layerwise_opd import parse_layer_ids
    student = parse_layer_ids(settings['layerwise_opd_student_layers'])
    teacher = parse_layer_ids(settings['layerwise_opd_teacher_layers'])
    if len(student) != 3 or len(set(student)) != 3 or student != teacher:
        raise ValueError('Dynamic full-vocab EA requires three identical ordered student/teacher layer IDs')
    return list(student)


def actor_loss(actor, inputs, old_head, *, metadata=None):
    """One shared student forward for the final loss and optional three layers."""
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from verl.utils.layerwise_opd import resolve_final_norm_and_lm_head
    from verl.utils.rep_distillation import compact_response_repr_by_positions, build_compact_rep_distillation_position_mask
    from verl.utils.pure_forward_kl import load_teacher_readout
    cfg = actor.config
    device = inputs['input_ids'].device
    if not hasattr(actor, '_ea_full_heads'):
        paths = list(cfg.full_vocab_opd_teacher_models) + [cfg.expertalign_base_model]
        actor._ea_full_heads = [load_teacher_readout(path, device)[1].to(torch.bfloat16).float() for path in paths]
    heads, base_head = actor._ea_full_heads[:-1], actor._ea_full_heads[-1]
    settings = metadata if metadata is not None else cfg
    layers = resolve_layerwise_layers(settings)
    if settings.get('layerwise_opd_dynamic_selection', False) and cfg.get('layerwise_opd_aggregation') != 'legacy_additive':
        raise ValueError('Dynamic full-vocab EA requires final KL + mean intermediate KL')
    last_k = int(cfg.get('layerwise_opd_last_k', 2000))
    final, middle = capture_prediction_readouts(actor.actor_module, inputs, layers, last_k)
    # The actor forward above is still awaiting backward.  Do not enter
    # summon_full_params here: FSDP forbids changing parameter state between a
    # forward and its backward hooks.  The LM head is an unwrapped/readout
    # module in the actor stack, so its weight can be consumed directly.
    _, head = resolve_final_norm_and_lm_head(actor.actor_module)
    student_head = head.weight
    teachers = torch.stack([inputs[f'ea_full_teacher_{i}'] for i in range(len(heads))])
    final_loss, weights = routed_reverse_kl(
        final, teachers, inputs['ea_full_base'], student_head, heads, base_head, inputs['response_mask'],
        route_student=inputs['ea_full_old_student'], route_head=old_head,
        chunk_size=int(cfg.get('full_vocab_opd_chunk_size', 32)))
    metrics = {'expertalign/full_vocab_final_kl': final_loss.detach().item(),
               'expertalign/skip_ratio': ((weights.sum(-1) == 0) * inputs['response_mask']).sum().item()
               / inputs['response_mask'].sum().item()}
    loss = final_loss
    if layers:
        compact, _ = compact_response_repr_by_positions(weights.sum(-1).unsqueeze(-1),
            inputs['response_mask'], 'last_k', last_k, last_k)
        layer_mask = build_compact_rep_distillation_position_mask(inputs['response_mask'], 'last_k', last_k, last_k)
        # Preserve final-route coverage and its denominator. Local rejection
        # produces zero loss but never changes the reduction denominator.
        layer_mask = layer_mask * (compact.squeeze(-1) > 0)
        layer_losses = []
        for slot, layer in enumerate(layers):
            if layer_mask.any():
                th = torch.stack([inputs[f'ea_full_layers_{i}'][:, slot] for i in range(len(heads))])
                value, _ = routed_reverse_kl(middle[:, slot], th, inputs['ea_full_base_layers'][:, slot],
                    student_head, heads, base_head, layer_mask,
                    chunk_size=int(cfg.get('full_vocab_opd_chunk_size', 32)))
            else:
                value = middle[:, slot].sum() * 0
            layer_losses.append(value)
            metrics[f'expertalign/full_vocab_layer_{layer}_kl'] = value.detach().item()
            if settings.get('layerwise_opd_dynamic_selection', False):
                metrics[f'actor/layerwise_opd_loss_slot_{slot}'] = value.detach().item()
        auxiliary = torch.stack(layer_losses).mean()
        loss = loss + float(cfg.get('layerwise_opd_coef', 1.0)) * auxiliary
        metrics['actor/layerwise_opd_loss'] = auxiliary.detach().item()
        metrics['actor/layerwise_opd_final_layer_weight'] = 1.0
        metrics['actor/layerwise_opd_intermediate_layer_weight'] = float(cfg.get('layerwise_opd_coef', 1.0)) / len(layers)
    return loss, metrics
