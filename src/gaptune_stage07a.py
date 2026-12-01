"""Stage07A's sole new objective path: frozen FAMO logits, live inverse loss.

ProBal-ASR uses FAMO as its underlying multitask optimizer. This ablation
removes dynamic task feedback; it is not ERM and does not invent an optimizer.
"""
import time
import torch
from gaptune_runtime import collate
from gaptune_pilot import GROUPS, execution_chunks
from gaptune_stage04_runtime import loss_one, elapsed, trace_identity

VERSION = 'stage07a_ssl_famo_evidence_v1'


class FrozenLogits:
    def __init__(self, device='cpu', dtype=torch.float32, eps=1e-8):
        self.xi = torch.zeros(6, device=device, dtype=dtype)
        self.eps = float(eps)
        self.updates = 0

    def coefficients(self, losses):
        if losses.shape != (6,) or not torch.isfinite(losses).all() or (losses < 0).any():
            raise ValueError('Six finite nonnegative task losses required')
        z = self.xi.softmax(-1)
        raw = z / (losses + self.eps)
        return z, raw / raw.sum()

    def state_dict(self):
        return dict(version='frozen_famo_logits_v1', xi=self.xi.detach().clone(),
                    eps=self.eps, updates=0, optimizer=None)

    def load_state_dict(self, state):
        assert state['version'] == 'frozen_famo_logits_v1'
        assert state['eps'] == self.eps and state['updates'] == 0
        assert state['optimizer'] is None and torch.count_nonzero(state['xi']) == 0
        self.xi.copy_(state['xi'])


def frozen_logits_update(model, tokens, optimizer, weights, stream, config):
    """Sequential z*log(L) backward, one global normalization/clip/Adam step.

    Exactly the S5 model-gradient path with xi=0; no task Adam, loss reread or
    after feedback is created. Logical task loss is CTCsum/4, never per microbatch.
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)
    start = time.perf_counter()
    logical = stream.next_update(6)
    z = weights.xi.softmax(-1).detach()
    losses = torch.zeros(6, device=z.device, dtype=z.dtype)
    micro = []
    forward_seconds = 0.
    for group, rows in logical:
        chunks = execution_chunks(rows, config['execution_audio_seconds'])
        assert len(chunks) == 1, 'Inherited S5 optimized path requires one chunk per group'
        batch = collate(chunks[0], tokens, z.device, 'research')
        ts = time.perf_counter()
        value, info = loss_one(model, batch)
        j = GROUPS.index(group)
        losses[j] = value.detach()
        (z[j] * torch.log(value + weights.eps)).backward()
        micro.append(dict(group_id=group, utterance_ids=info['utterance_ids'],
            audio_seconds=info['audio_seconds'], padded_audio_seconds=info['padded_audio_seconds'],
            ctc_sum=float(value.detach() * 4), alignment_min_slack=min(info['alignment_slack'])))
        del batch, value
        forward_seconds += elapsed(ts)
    _, a = weights.coefficients(losses)
    normalizer = (z / (losses + weights.eps)).sum().detach()
    for parameter in model.parameters():
        if parameter.grad is not None:
            parameter.grad.div_(normalizer)
    ts = time.perf_counter()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config['grad_clip'], error_if_nonfinite=True)
    optimizer.step()
    optimizer_seconds = elapsed(ts)
    assert not weights.xi.requires_grad and torch.count_nonzero(weights.xi) == 0
    return dict(seconds=elapsed(start), logical_batches=6, execution_microbatches=6,
        microbatches=micro, batch_trace_sha256=trace_identity(logical),
        group_order=[g for g, _ in logical], L_before=losses.tolist(), L_after=None,
        xi=weights.xi.tolist(), z=z.tolist(), a0=a.tolist(), m=z.tolist(), a=a.tolist(),
        gradient_norm=float(norm), clip_triggered=bool(norm > config['grad_clip']),
        feedback={'status': 'NOT_APPLICABLE_FROZEN_LOGITS'}, controller_updates=0,
        phase_seconds=dict(before_and_backward=forward_seconds, optimizer=optimizer_seconds,
                           after_feedback_forward=0.),
        counts=dict(gradient_student_forwards=6, pre_read_student_forwards=0,
                    after_student_forwards=0, reference_forwards=0),
        audio_seconds=sum(v['audio_seconds'] for v in micro),
        examples=sum(len(v['utterance_ids']) for v in micro),
        extra_student_audio_seconds=0., reference_audio_seconds=0.,
        task_optimizer_created=False)
