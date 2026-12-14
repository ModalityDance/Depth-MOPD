"""Opt-in shared-BPE teacher adapter with special-token prefix marginals.

Ordinary response IDs are preserved. Special input tokens expand causally,
without merging a future response token into the current prefix. Multi-piece
candidate scores fix their canonical earlier pieces and marginalize the final
piece over teacher tokens completing its text prefix. This is a restricted
sequence-prefix score, not a normalized student-vocabulary distribution.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import torch
import torch.distributed as dist


@dataclass
class TeacherJob:
    sequence: list
    response: list
    candidates: torch.Tensor
    label: object


def pack_jobs(jobs, token_budget):
    groups, current, total = [], [], 0
    for job in sorted(jobs, key=lambda j: len(j.sequence)):
        if len(job.sequence) > token_budget:
            # Expansion is bounded by the original model context, not silently
            # truncated to the forward batching budget.
            if current:
                groups.append(current)
                current, total = [], 0
            groups.append([job])
            continue
        if current and total + len(job.sequence) > token_budget:
            groups.append(current)
            current, total = [], 0
        current.append(job)
        total += len(job.sequence)
    if current:
        groups.append(current)
    return groups


def collate_jobs(jobs, pad_id, device):
    width = max(len(j.sequence) for j in jobs)
    response_width = max(len(j.response) for j in jobs)
    k = jobs[0].candidates.shape[-1]
    ids = torch.full((len(jobs), width), pad_id, dtype=torch.long, device=device)
    attention = torch.zeros_like(ids)
    responses = torch.full((len(jobs), response_width), pad_id, dtype=torch.long, device=device)
    candidates = torch.zeros((len(jobs), response_width, k), dtype=torch.long, device=device)
    mask = torch.zeros_like(responses)
    for i, job in enumerate(jobs):
        n = len(job.response)
        ids[i, -len(job.sequence):] = torch.tensor(job.sequence, device=device)
        attention[i, -len(job.sequence):] = 1
        responses[i, -n:] = torch.tensor(job.response, device=device)
        candidates[i, -n:] = job.candidates.to(device)
        mask[i, -n:] = 1
    return dict(input_ids=ids, attention_mask=attention,
                position_ids=(attention.cumsum(-1)-1).clamp_min(0),
                responses=responses, response_mask=mask), candidates


class SharedBPETeacherAdapter:
    def __init__(self, student_path, teacher_path):
        from transformers import AutoTokenizer
        self.student = AutoTokenizer.from_pretrained(student_path, local_files_only=True)
        self.teacher = AutoTokenizer.from_pretrained(teacher_path, local_files_only=True)
        source = json.loads((Path(student_path)/'tokenizer.json').read_text())
        target = json.loads((Path(teacher_path)/'tokenizer.json').read_text())
        merges = lambda x: [tuple(v.split(' ', 1) if isinstance(v, str) else v)
                            for v in x['model']['merges']]
        if source['model']['vocab'] != target['model']['vocab'] or merges(source) != merges(target):
            raise ValueError('Adapter requires identical ordinary BPE IDs and merges')
        sa = {v['id']: v['content'] for v in source['added_tokens']}
        ta = {v['id']: v['content'] for v in target['added_tokens']}
        self.mapping = {}
        for token_id in sa.keys() | ta.keys():
            if sa.get(token_id) != ta.get(token_id):
                if token_id not in sa:
                    raise ValueError(f'Teacher-only added-token ID {token_id}')
                self.mapping[token_id] = self.teacher.encode(sa[token_id], add_special_tokens=False)
        self.mapping[self.student.eos_token_id] = [self.teacher.eos_token_id]
        self.mapping[self.student.bos_token_id] = [self.teacher.bos_token_id or self.teacher.pad_token_id]
        self.multi = {i: ids for i, ids in self.mapping.items() if len(ids) > 1}
        endings = {self.teacher.decode([ids[-1]]) for ids in self.multi.values()}
        if endings != {'>'}:
            raise ValueError(f'Unvalidated multi-piece terminal fragments: {endings}')
        self.completions = [i for i in range(len(self.teacher))
                            if self.teacher.decode([i], skip_special_tokens=False).startswith('>')]
        if not self.completions:
            raise ValueError('No teacher tokens complete the marker prefix')
        self.assistant_id = self.student.convert_tokens_to_ids('<｜Assistant｜>')

    def expand(self, token_id):
        return self.mapping.get(token_id, [token_id])

    def prepare_row(self, prompt_ids, response_ids, raw_prompt):
        if self.assistant_id not in prompt_ids:
            raise ValueError('Expected native R1 assistant delimiter in student prompt')
        last = len(prompt_ids)-1-prompt_ids[::-1].index(self.assistant_id)
        prefill = self.student.decode(prompt_ids[last+1:], skip_special_tokens=False)
        messages = raw_prompt.tolist() if hasattr(raw_prompt, 'tolist') else list(raw_prompt)
        native = self.teacher.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        teacher_prompt = self.teacher.encode(native+prefill, add_special_tokens=False)
        body, positions = [], []
        for token in response_ids:
            positions.append(len(body))
            body.extend(self.expand(token))
        return teacher_prompt, body, positions

    def score(self, worker, data):
        from verl import DataProto
        if worker.use_ulysses_sp:
            raise ValueError('Cross-tokenizer adapter currently requires reward SP=1')
        if any(data.meta_info.get(k, False) for k in
               ['full_vocab_opd', 'expertalign_full_vocab', 'use_layerwise_opd_distillation',
                'use_rep_distillation', 'use_direct_softmax_distillation']):
            raise ValueError('Cross-tokenizer adapter supports final-policy top-k OPD/EA only')
        if data.meta_info.get('top_k_strategy', 'only_stu') != 'only_stu':
            raise ValueError('Cross-tokenizer adapter requires only_stu')
        device = data.batch['input_ids'].device
        source_ids = data.batch['student_top_k_ids']
        batch_size, response_width, k = source_ids.shape
        entropy_enabled = data.meta_info.get('compute_teacher_entropy', True)
        temperature = float(data.meta_info.get('teacher_temperature', 1.0))
        prompt_width = data.batch['input_ids'].shape[1]-response_width
        rows, jobs = [], []
        for row in range(batch_size):
            active = int(data.batch['response_mask'][row].sum())
            if active < 1:
                raise ValueError('Empty student response')
            pids = data.batch['input_ids'][row, :prompt_width]
            pmask = data.batch['attention_mask'][row, :prompt_width].bool()
            response = data.batch['responses'][row, :active].tolist()
            prompt, body, offsets = self.prepare_row(pids[pmask].tolist(), response,
                                                   data.non_tensor_batch['raw_prompt'][row])
            if len(prompt)+len(body) > worker.reward_module.config.max_position_embeddings:
                raise ValueError('Expanded teacher context exceeds model context; no truncation applied')
            query = torch.zeros((len(body), k+1), dtype=torch.long)
            original = source_ids[row, :active].cpu()
            mapped = original.clone()
            for sid, tids in self.mapping.items():
                mapped[original == sid] = tids[0]
            query[torch.tensor(offsets), :k] = mapped
            job = TeacherJob(prompt+body, body, query, row)
            rows.append((prompt, body, offsets, original, mapped))
            jobs.append(job)
        outputs = dict(teacher_on_student_log_probs=torch.zeros((batch_size,response_width,k),device=device),
            teacher_top_k_ids=torch.zeros((batch_size,response_width,k),dtype=torch.long,device=device),
            teacher_top_k_log_probs=torch.zeros((batch_size,response_width,k),device=device),
            teacher_valid_counts=torch.full((batch_size,response_width), k,dtype=torch.long,device=device),
            overlap_mask=torch.zeros((batch_size,response_width,k),device=device),
            teacher_in_student_mask=torch.zeros((batch_size,response_width,k),device=device))
        if entropy_enabled:
            outputs['teacher_entropy'] = torch.zeros((batch_size,response_width),device=device)
        branches = []
        full_count, reused_count = 0, 0

        def run_jobs(work, consume, entropy):
            groups = pack_jobs(work, int(worker.config.forward_max_token_len_per_gpu))
            count = torch.tensor(len(groups), device=device)
            if dist.is_initialized():
                dist.all_reduce(count, op=dist.ReduceOp.MAX)
            dummy = TeacherJob([self.teacher.pad_token_id, 0], [0], torch.zeros((1,k+1),dtype=torch.long), None)
            for index in range(int(count)):
                group = groups[index] if index < len(groups) else [dummy]
                tensors, candidates = collate_jobs(group, self.teacher.pad_token_id, device)
                values = worker._forward_micro_batch(tensors, student_top_k_ids=candidates,
                    compute_entropy=entropy, top_k=k, strategy='only_stu',
                    teacher_temperature=temperature, marginal_token_ids=self.completions)
                for item, job in enumerate(group):
                    if job.label is not None:
                        consume(job, [None if v is None else v[item,-len(job.response):] for v in values])

        def consume_main(job, values):
            nonlocal full_count, reused_count
            row = job.label
            logp, on_ids, native_ids, native_lp, entropy, *_ = values
            prompt, body, offsets, original, mapped = rows[row]
            positions = torch.tensor(offsets, device=device)
            n = len(offsets)
            result = on_ids[positions,:k].clone()
            outputs['teacher_top_k_ids'][row,:n] = native_ids[positions]
            outputs['teacher_top_k_log_probs'][row,:n] = native_lp[positions]
            outputs['overlap_mask'][row,:n] = (mapped.to(device).unsqueeze(-1) == native_ids[positions].unsqueeze(-2)).any(-1).float()
            outputs['teacher_in_student_mask'][row,:n] = (mapped.to(device).unsqueeze(-2) == native_ids[positions].unsqueeze(-1)).any(-1).float()
            if entropy_enabled:
                outputs['teacher_entropy'][row,:n] = entropy[positions]
            for sid, ids in self.multi.items():
                for t, slot in (original == sid).nonzero().tolist():
                    full_count += 1
                    start = offsets[t]
                    if body[start:start+len(ids)-1] == ids[:-1] and start+len(ids) <= len(body):
                        result[t,slot] = logp[start:start+len(ids)-1].sum()+on_ids[start+len(ids)-1,-1]
                        reused_count += 1
                    else:
                        prefix = (prompt+body)[:len(prompt)+start]
                        branches.append(TeacherJob(prefix+ids, ids,
                            torch.zeros((len(ids),k+1),dtype=torch.long), (row,t,slot)))
            outputs['teacher_on_student_log_probs'][row,:n] = result

        def consume_branch(job, values):
            row,t,slot = job.label
            logp,on_ids,*_ = values
            outputs['teacher_on_student_log_probs'][row,t,slot] = logp[:-1].sum()+on_ids[-1,-1]

        worker.reward_module.eval()
        with torch.no_grad(), worker.ulysses_sharding_manager:
            run_jobs(jobs, consume_main, entropy_enabled)
            run_jobs(branches, consume_branch, False)
        valid = data.batch['response_mask'].bool()
        if not torch.isfinite(outputs['teacher_on_student_log_probs'][valid]).all():
            raise RuntimeError('Nonfinite adapted teacher scores')
        print(f'CROSS_TOKENIZER_SCORE step={data.meta_info.get("global_steps",-1)} rows={batch_size} '
              f'positions={int(valid.sum())} special_candidates={full_count} '
              f'reused={reused_count} prefix_replays={len(branches)} '
              'token_mask_unchanged=True topk_diagnostics=native_teacher', flush=True)
        return DataProto.from_dict(tensors=outputs)
