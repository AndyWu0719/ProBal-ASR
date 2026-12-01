"""run-v9 (OP-v1, 2026-11-11): in-training development-set loss, best-so-far weights and pre-registered weight snapshots.

New file; used only when a configuration sets `devloss_interval` and/or `save_weights_steps` (protocol h20_supp_v9 with
`op_features`). Nothing here runs for a run-v8-style configuration.

Definition of the development loss (the pre-registration's reading of "lowest loss on the development data"):
  for every duration-packed logical batch of the development subset (same packing as endpoint decoding: probal_sets.decode_packs at
  the set's logical_audio_seconds), the same quantity as the training loss `loss_one`, i.e. sum over the batch's utterances of
  the CTC negative log-likelihood divided by 4, evaluated in EVAL mode (no dropout, no LayerDrop, no SpecAugment, no HF masking)
  under torch.no_grad(). `total` = unweighted mean over ALL batches (not weighted by group); `groups[g]` = mean over group g's
  batches. An utterance whose CTC target is not alignable would have infinite loss; it is excluded from the sums and counted in
  `n_unalignable` (expected 0, checked beforehand on CPU). `ctc_sum_per_audio_second` is a diagnostic only and never used to select.

Isolation: the evaluation runs inside feedback.isolated_rng (RNG of python/numpy/torch/CUDA and model-owned generators captured
and restored), buffers are captured and restored, the train/eval flag is restored. It never touches the optimizer, the sampler or
the controller, and does not change parameters. Verified in tests/test_op_features.py by comparing full-state signatures.

Files (all under the run directory):
  devloss.jsonl                  one JSON line per evaluation: step, total, groups, n_batches, n_unalignable, ... (append-only; on --resume
                                 rows after the restored checkpoint step are archived under recovery/ and re-computed)
  checkpoints/devbest.pth        {'model': state_dict, 'step', 'kind': 'devbest', ...}; overwritten (atomically) when `total` strictly improves
  checkpoints/devbest.json       sidecar: step, total, bytes, sha256_reread (re-read from disk after writing; research AGENTS.md 5.6)
  checkpoints/step<NNNNNN>.pth   weights at the pre-registered `save_weights_steps` (+ .json sidecar)
Order inside one update step s (devloss step): log row -> dev evaluation -> append devloss row -> rolling checkpoint save (whose meta already
contains the new best) -> only then devbest/step files. Hence on resume the checkpoint's own best bookkeeping is authoritative and a
devbest file that lags it (crash between save and write) is rewritten from the restored model.
"""
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

import gaptune_pilot as set1
import gaptune_stage07_set5 as set5
import probel_stage10_feedback as feedback
import probal_supplement as base
from gaptune_runtime import collate, read_manifest

VERSION = 'op_devloss_v1'
NAMESPACE = 'probal_op/devloss/v1'


def devloss_interval(cfg):
    value = cfg.get('devloss_interval')
    return int(value) if value else 0


def weight_steps(cfg):
    return sorted({int(s) for s in (cfg.get('save_weights_steps') or [])})


def file_sha256(path, block=16 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(block), b''):
            h.update(chunk)
    return h.hexdigest()


def state_signature(model, optimizer=None, stream=None, weights=None):
    """Content digests of everything a development evaluation must leave unchanged."""
    custom = feedback.model_generators(model)
    names = {n for n, _ in model.named_parameters()}; state = model.state_dict()
    sig = dict(parameters=feedback.state_digest({k: v for k, v in state.items() if k in names}),
               buffers=feedback.state_digest({k: v for k, v in state.items() if k not in names}),
               rng=feedback.state_digest(feedback.capture_rng(custom)), training=bool(model.training))
    if optimizer is not None:
        sig['optimizer'] = feedback.state_digest(optimizer.state_dict())
    if stream is not None:
        sig['sampler'] = feedback.state_digest(stream.state_dict())
    if weights is not None:
        sig['allocation'] = feedback.state_digest(weights.state_dict())
    return sig


class DevLoss:
    """Development-subset loss evaluator (see module docstring for the definition)."""

    def __init__(self, cfg, tokens, rows=None):
        self.cfg = cfg; self.tokens = tokens
        rows = read_manifest(cfg['dev_manifest']) if rows is None else rows
        assert rows and all(r['split'] == 'dev' for r in rows), 'DevLoss reads only the development split'
        if rows is not None and cfg.get('dev_count') is not None:
            assert len(rows) == cfg['dev_count'], 'Development subset size differs from the configuration'
        from probal_sets import decode_packs
        packs = decode_packs(rows, cfg['logical_audio_seconds'])
        self.groups = sorted(packs)
        self.batches = [(g, set1.execution_chunks(pack, cfg['execution_audio_seconds'])) for g in self.groups for pack in packs[g]]
        assert sum(len(c) for _, ch in self.batches for c in ch) == len(rows)

    def evaluate(self, model, step, forward=None, collate_fn=None):
        forward = forward or set5.evaluation_forward; collate_fn = collate_fn or collate
        device = next(model.parameters()).device
        custom = feedback.model_generators(model); was_training = model.training
        saved = feedback.capture_forward_state(model, custom)
        started = time.perf_counter(); per_batch = []; unalignable = 0; audio = 0.
        try:
            model.eval()
            with feedback.isolated_rng(self.cfg['seed'], step, 'dev', NAMESPACE, custom):
                with torch.no_grad():
                    for group, chunks in self.batches:
                        total = 0.
                        for chunk in chunks:
                            batch = collate_fn(chunk, self.tokens, device, 'research')
                            losses, enc, lengths, info = forward(model, batch)
                            values = losses.detach().double().cpu().tolist(); alignable = info['ctc_alignable']
                            unalignable += sum(not a for a in alignable); audio += info['audio_seconds']
                            total += sum(v for v, a in zip(values, alignable) if a) / 4.
                            del batch, losses, enc, lengths
                        per_batch.append((group, total))
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
        finally:
            model.train(was_training)
            feedback.restore_forward_state(model, saved, custom)
        values = [v for _, v in per_batch]
        assert values and all(np.isfinite(values)), 'Nonfinite development loss'
        groups = {g: float(np.mean([v for gg, v in per_batch if gg == g])) for g in self.groups}
        return dict(step=int(step), total=float(np.mean(values)), groups=groups, n_batches=len(values), n_unalignable=int(unalignable),
                    ctc_sum_per_audio_second=float(4. * sum(values) / audio) if audio else None,
                    eval_seconds=time.perf_counter() - started, definition=VERSION, utc=base.now())


def _atomic_write_lines(path, data):
    tmp = path.with_name(path.name + f'.recovery_writing.{os.getpid()}')
    with tmp.open('xb') as handle:
        handle.write(data); handle.flush(); os.fsync(handle.fileno())
    tmp.replace(path)


class Recorder:
    """Bookkeeping around DevLoss: devloss.jsonl, best-so-far weights, snapshot weights, resume reconciliation."""

    def __init__(self, cfg, out, meta, tokens, dev=None):
        self.cfg = cfg; self.out = Path(out); self.meta = meta
        self.interval = devloss_interval(cfg); self.wsteps = weight_steps(cfg)
        self.log = self.out / 'devloss.jsonl'
        self.best_path = self.out / 'checkpoints/devbest.pth'; self.best_meta = self.out / 'checkpoints/devbest.json'
        self.dev = dev if dev is not None else (DevLoss(cfg, tokens) if self.interval else None)
        if self.interval:
            meta.setdefault('devloss', dict(best_loss=None, best_step=None, evaluations=0, seconds=0.))

    # ---- decisions
    def eval_steps(self, upto):
        """Steps <= upto at which a development loss is (to be) recorded: every `interval` updates, plus (run-v10) the final update when `steps` is not a
        multiple of the interval, so that the best-so-far candidate set contains the final state. For a run-v9 style configuration (steps = 4000, interval 200)
        this is exactly the old list."""
        out = list(range(self.interval, upto + 1, self.interval))
        final = int(self.cfg['steps'])
        if final <= upto and final % self.interval:
            out.append(final)
        return out

    def due(self, step):
        return bool(self.interval) and (step % self.interval == 0 or step == int(self.cfg['steps']))

    def needs_save(self, step):
        return self.due(step) or step in self.wsteps

    # ---- evaluation (called after update `step`, before the rolling save)
    def record(self, model, step, forward=None, collate_fn=None):
        row = self.dev.evaluate(model, step, forward=forward, collate_fn=collate_fn)
        state = self.meta['devloss']
        improved = state['best_loss'] is None or row['total'] < state['best_loss']
        if improved:
            state['best_loss'] = row['total']; state['best_step'] = int(step)
        state['evaluations'] += 1; state['seconds'] += row['eval_seconds']
        self.meta['evaluation_seconds'] = self.meta.get('evaluation_seconds', 0.) + row['eval_seconds']
        with self.log.open('a') as handle:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n'); handle.flush(); os.fsync(handle.fileno())
        return improved

    # ---- weight files (called after the rolling save of `step`)
    def write_weights(self, path, model, step, kind, dev_total=None):
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f'.writing.{os.getpid()}')
        if tmp.exists():
            raise FileExistsError(f'Preserve and inspect incomplete serialization: {tmp}')
        payload = dict(model=model.state_dict(), step=int(step), kind=kind, version=VERSION, dev_total=dev_total,
                       config_run_id=self.cfg.get('run_id'))
        with tmp.open('xb') as handle:
            torch.save(payload, handle); handle.flush(); os.fsync(handle.fileno())
        tmp.replace(path)
        side = dict(status='COMPLETE', kind=kind, step=int(step), path=str(path), bytes=path.stat().st_size,
                    sha256_reread=file_sha256(path), dev_total=dev_total, utc=base.now())
        base.write_json(path.with_suffix('.json'), side)
        return side

    def after_save(self, model, step, improved):
        written = []
        if improved:
            written.append(self.write_weights(self.best_path, model, step, 'devbest', self.meta['devloss']['best_loss']))
        if step in self.wsteps:
            row = self.last_total(step)
            written.append(self.write_weights(self.out / f'checkpoints/step{step:06d}.pth', model, step, 'snapshot', row))
        return written

    def last_total(self, step):
        if not self.log.exists():
            return None
        for line in reversed(self.log.read_bytes().splitlines()):
            row = json.loads(line)
            if row['step'] == step:
                return row['total']
        return None

    # ---- resume
    def reconcile(self, model, start):
        """Make devloss.jsonl, the best-so-far weights and the snapshot files consistent with the restored checkpoint at `start`."""
        if self.interval:
            expected = self.eval_steps(start)
            kept, tail = [], []
            if self.log.exists():
                lines = self.log.read_bytes().splitlines(keepends=True)
                for index, line in enumerate(lines):
                    try:
                        row = json.loads(line)
                    except (ValueError, UnicodeDecodeError):
                        tail = lines[index:]; break
                    if row['step'] <= start:
                        kept.append((row, line))
                    else:
                        tail = lines[index:]; break
            if [r['step'] for r, _ in kept] != expected:
                raise RuntimeError(f'devloss.jsonl rows {[r["step"] for r, _ in kept]} differ from the expected evaluations {expected} up to step {start}')
            if tail or not self.log.exists():
                if tail:
                    archive = self.out / 'recovery' / f'devloss_tail_after_{start:06d}_{time.time_ns()}.jsonl'
                    archive.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open('xb') as handle:
                        handle.write(b''.join(tail)); handle.flush(); os.fsync(handle.fileno())
                _atomic_write_lines(self.log, b''.join(line for _, line in kept))
            state = self.meta['devloss']
            best = None
            for row, _ in kept:
                if best is None or row['total'] < best[1]:
                    best = (row['step'], row['total'])
            if (best or (None, None))[0] != state['best_step'] or (best is not None and best[1] != state['best_loss']):
                raise RuntimeError(f'Best-so-far in the checkpoint {state} differs from devloss.jsonl {best}')
            if state['evaluations'] != len(kept):
                raise RuntimeError('Evaluation count in the checkpoint differs from devloss.jsonl')
            side = json.loads(self.best_meta.read_text()) if self.best_meta.exists() else None
            if state['best_step'] is None:
                if self.best_path.exists() or side:
                    raise RuntimeError('devbest files exist although no evaluation is recorded in the checkpoint')
            else:
                good = (side is not None and side['step'] == state['best_step'] and self.best_path.exists()
                        and self.best_path.stat().st_size == side['bytes'])
                if not good:
                    if state['best_step'] != start:
                        raise RuntimeError(f"devbest.pth is not the checkpoint's best step {state['best_step']} and the model is at step {start}")
                    self.write_weights(self.best_path, model, start, 'devbest', state['best_loss'])
        for s in self.wsteps:
            path = self.out / f'checkpoints/step{s:06d}.pth'
            side = path.with_suffix('.json')
            if s == start and not (path.exists() and side.exists()):
                self.write_weights(path, model, s, 'snapshot', self.last_total(s) if self.interval else None)
            elif s < start and not (path.exists() and side.exists()):
                raise RuntimeError(f'snapshot for step {s} is missing although the checkpoint is at step {start}')

    def summary(self):
        state = self.meta.get('devloss')
        return dict(version=VERSION, interval=self.interval, save_weights_steps=self.wsteps, definition='mean over all dev batches of loss_one in eval mode',
                    best_step=None if state is None else state['best_step'], best_loss=None if state is None else state['best_loss'],
                    evaluations=0 if state is None else state['evaluations'], eval_seconds=0. if state is None else state['seconds'],
                    log=str(self.log))
