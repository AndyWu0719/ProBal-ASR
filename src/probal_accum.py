"""run-v10 (OP-v1 stage 3, 2026-11-12): paper-style 16-batch gradient accumulation over single-group batches in random order.

New file; used only when a configuration sets `sampler: accum_single_group_v1` (protocol h20_supp_v10 with an `accum` section).
Nothing here runs for a run-v9 style configuration.

What is reproduced from the published CTC-DRO setup (paper page + public code `Bartelds/ctc-dro`, mirrored in third_party/espnet/espnet2/asr/dro_ctc.py):
  * every batch holds utterances of ONE group (the fixed duration-packed batches of D_fit, cap = logical_audio_seconds, i.e. ~50 s);
  * batches are visited in random order, each batch exactly once per epoch (a fresh random permutation of all batches per epoch);
  * the gradients of 16 consecutive batches are accumulated, then one clipped Adam step is taken (an update);
  * CTC-DRO ('M2'): upstream `DROCTCLoss(accumulation=True, smoothing=alpha, agg='sum', normalize_grad=True)` semantics. Per batch the group's summed CTC
    is stored; as soon as EVERY group has at least one stored value, q_g <- q_g * exp(eta * mean(stored_g) / (q_g + alpha)), q += 1e-10, q /= sum(q), the
    store is emptied, and the CURRENT batch is weighted with the UPDATED q (batch loss = sum_u CTC_u * q_g * G). The q update is therefore tied to coverage,
    not to the optimizer step. Verified against the upstream class in tests/test_accum.py.
What is deliberately NOT changed (so that only sampling/accumulation differs from stages 1-2): per-batch loss scale (CTC sum / 4, then the mean over the 16
batches), gradient clipping 5, Adam, weight decay, the initial state of every seed, standard regularisation, precision. The ESPnet batch-size-mean scaling of the
upstream trainer is NOT reproduced (pre-registered as an unmatched item).
The draw order is this class's own stream, seeded with [seed, SAMPLER_SALT]; it does not depend on the method, so ERM and CTC-DRO of one seed see the same batches.
"""
import copy
import hashlib
import json
import time

import numpy as np
import torch

import gaptune_pilot as set1
from gaptune_pilot import duration_packs, execution_chunks
from gaptune_runtime import collate
from gaptune_stage04_runtime import loss_one, trace_identity

KIND = 'accum_single_group_v1'
SAMPLER_SALT = 20261112


class AccumStream:
    """Continuous stream of single-group batches: a fresh random permutation of all batches per epoch; `next_update(n)` returns n consecutive batches."""
    kind = KIND

    def __init__(self, rows, seed, target, accum=16):
        self.packs = duration_packs(rows, target); self.groups = sorted(self.packs); self.accum = int(accum); self.seed = int(seed)
        self.items = [(g, i) for g in self.groups for i in range(len(self.packs[g]))]
        self.rng = np.random.RandomState([self.seed, SAMPLER_SALT])
        self.order = self.rng.permutation(len(self.items)).tolist(); self.position = 0
        self.epochs_started = 1; self.batches_drawn = 0; self.steps = 0

    def next_update(self, n=None):
        n = self.accum if n is None else int(n)
        assert n == self.accum, 'The accumulation size is part of the stream identity'
        chosen = []
        for _ in range(n):
            if self.position >= len(self.order):
                self.order = self.rng.permutation(len(self.items)).tolist(); self.position = 0; self.epochs_started += 1
            g, i = self.items[self.order[self.position]]; self.position += 1
            chosen.append((g, self.packs[g][i]))
        self.steps += 1; self.batches_drawn += n
        return chosen

    @property
    def epochs_drawn(self):
        return self.batches_drawn / len(self.items)

    def pack_identity(self):
        # same formula as gaptune_pilot.BalancedStream.pack_identity: identical value iff the batch composition is identical
        return hashlib.sha256(json.dumps({g: [[r['utt_id'] for r in p] for p in self.packs[g]] for g in self.groups}, sort_keys=True).encode()).hexdigest()

    def state_dict(self):
        return copy.deepcopy(dict(kind=KIND, rng=self.rng.get_state(), order=self.order, position=self.position, epochs_started=self.epochs_started,
                                  batches_drawn=self.batches_drawn, steps=self.steps, groups=self.groups, pack_identity=self.pack_identity(),
                                  accum=self.accum, seed=self.seed))

    def load_state_dict(self, d):
        assert d['groups'] == self.groups and d['pack_identity'] == self.pack_identity(), 'Batch composition differs'
        if d.get('kind') != KIND:
            # The initial snapshot of a seed was written by the six-group BalancedStream. Only the composition of the batches is shared; the draw order of this
            # stream is its own, so the snapshot's order/position/rng are deliberately ignored.
            assert d['steps'] == 0 and self.steps == 0, 'A foreign sampler state is accepted only as an initial (step 0) snapshot'
            return
        assert d['accum'] == self.accum and d['seed'] == self.seed
        self.rng.set_state(d['rng']); self.order = list(d['order']); self.position = int(d['position']); self.epochs_started = int(d['epochs_started'])
        self.batches_drawn = int(d['batches_drawn']); self.steps = int(d['steps'])


class AccumAllocation(set1.Allocation):
    """M0: fixed uniform q (never updated). M2: upstream DROCTCLoss(accumulation=True) coverage rule (see module docstring).
    `updates` counts optimizer updates for M2 (0 for M0), the trainer's bookkeeping assertion; `q_updates` counts q updates."""

    def __init__(self, method, eta=0., alpha=.1, rho=0.):
        assert method in ('M0', 'M2') and rho == 0., 'Accumulation protocol: ERM and CTC-DRO (rho = 0) only'
        super().__init__(method, eta, alpha, rho)
        self.stored = {g: [] for g in set1.GROUPS}; self.q_updates = 0

    def observe(self, group, ctc_sum):
        """Record one single-group batch (summed CTC of its utterances). True iff q was updated by this batch (and must weight this batch)."""
        if self.method != 'M2':
            return False
        value = float(ctc_sum)
        assert np.isfinite(value) and value >= 0
        self.stored[group].append(value)
        if any(len(v) == 0 for v in self.stored.values()):
            return False
        scores = np.array([float(np.mean(self.stored[g])) for g in set1.GROUPS], dtype=np.float64)
        delta = self.eta * scores / (self.q + self.alpha)
        if np.max(delta) > 700:
            raise FloatingPointError('Unstable training-weight exponent; no silent clipping')
        q = self.q * np.exp(delta) + 1e-10
        q /= q.sum()
        assert np.isfinite(q).all() and (q > 0).all() and abs(q.sum() - 1) < 1e-10
        self.q = q; self.last_scores = scores.tolist(); self.q_updates += 1
        self.stored = {g: [] for g in set1.GROUPS}
        return True

    def state_dict(self):
        state = super().state_dict()
        state.update(kind=KIND, stored={g: list(v) for g, v in self.stored.items()}, q_updates=self.q_updates)
        return state

    def load_state_dict(self, d):
        assert d.get('kind') == KIND, 'Not an accumulation allocation state'
        super().load_state_dict(d)
        assert list(d['stored']) == list(set1.GROUPS)
        self.stored = {g: [float(x) for x in d['stored'][g]] for g in set1.GROUPS}; self.q_updates = int(d['q_updates'])


def accum_update(model, tokens, optimizer, weights, stream, cfg):
    """One optimizer update = `accum_batches` single-group batches (gradients accumulated), then one clipped Adam step."""
    assert cfg['method'] in ('M0', 'M2') and isinstance(stream, AccumStream) and isinstance(weights, AccumAllocation)
    accum = int(cfg['accum_batches']); groups = list(set1.GROUPS); n_groups = len(groups)
    model.train(); optimizer.zero_grad(set_to_none=True)
    start = time.perf_counter()
    logical = stream.next_update(accum)
    q_before = weights.q.copy(); L_sum = np.zeros(n_groups); counts = np.zeros(n_groups, dtype=int); micro = []; covers = []
    for position, (group, rows) in enumerate(logical):
        assert len(execution_chunks(rows, cfg['execution_audio_seconds'])) == 1
        batch = collate(rows, tokens, 'cuda:0', 'research')
        loss, info = loss_one(model, batch)                       # CTC sum / 4 (graph attached)
        raw = float(loss.detach()) * 4.                            # summed CTC of the batch, the quantity the upstream class stores
        if weights.observe(group, raw):
            covers.append(position)
        j = groups.index(group)
        multiplier = float(weights.q[j] * n_groups) if cfg['method'] == 'M2' else 1.
        ((loss * 4.) * multiplier / (cfg['loss_divisor'] * accum)).backward()
        del loss
        L_sum[j] += raw / 4.; counts[j] += 1
        micro.append(dict(group_id=group, utterance_ids=info['utterance_ids'], audio_seconds=info['audio_seconds'], padded_audio_seconds=info['padded_audio_seconds'],
                          ctc_sum=raw, alignment_min_slack=min(info['alignment_slack']), q_multiplier=multiplier))
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'], error_if_nonfinite=True)
    optimizer.step()
    if cfg['method'] == 'M2':
        weights.updates += 1
    if next(model.parameters()).device.type == 'cuda':
        torch.cuda.synchronize()
    audio = sum(m['audio_seconds'] for m in micro)
    return dict(seconds=time.perf_counter() - start, logical_batches=accum, execution_microbatches=accum, microbatches=micro,
                batch_trace_sha256=trace_identity(logical), group_order=[g for g, _ in logical], L_before=L_sum.tolist(), L_after=None,
                a=weights.q.tolist(), q_used=q_before.tolist(), q_after=weights.q.tolist(), group_batch_counts=counts.tolist(), cover_positions=covers,
                q_updates_total=weights.q_updates, epochs_drawn=stream.epochs_drawn, gradient_norm=float(norm), clip_triggered=bool(norm > cfg['grad_clip']),
                audio_seconds=audio, examples=sum(len(m['utterance_ids']) for m in micro), extra_student_audio_seconds=0., phase_seconds={},
                train_rng_restored=True, model_buffers_restored=True)
