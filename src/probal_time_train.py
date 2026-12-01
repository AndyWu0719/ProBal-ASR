#!/usr/bin/env python
"""Competitive fixed-step / measured-training-time entry point with full resume."""
import argparse
import gc
import importlib.metadata
import json
import math
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time

from probal_paths import ROOT as TREE

import numpy as np
import torch
import probal_competitive as core
import probal_time_grid as grid

STOP_REQUESTED = None


def handle_signal(number, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = f'signal:{number}'


def resource_stop(cfg, started):
    if STOP_REQUESTED:
        return STOP_REQUESTED
    if cfg.get('stop_file') and Path(cfg['stop_file']).exists():
        return 'stop_file'
    if cfg.get('max_command_seconds') and time.perf_counter() - started >= cfg['max_command_seconds']:
        return 'max_command_seconds'
    return None


def initial_identity(cfg, state):
    path = Path(cfg['initial_state']); manifest = core.read(cfg['initial_manifest'])
    if 'initializations' in manifest:
        manifest = next(x for x in manifest['initializations'] if x['seed'] == cfg['seed'])
    assert manifest['seed'] == cfg['seed']
    digest = core.sha256(path)
    assert digest == manifest['checkpoint_sha256'], 'Initial snapshot differs from receipt'
    return dict(path=str(path.resolve()), sha256=digest, bytes=path.stat().st_size, seed=cfg['seed'],
                sampler_sha256=core.signature(state['sampler']), recorded_rng_sha256=core.signature(state['rng']),
                manifest_path=str(Path(cfg['initial_manifest']).resolve()), manifest_sha256=core.sha256(cfg['initial_manifest']))


def timed_update(model, tokens, optimizer, weights, stream, cfg):
    device = next(model.parameters()).device
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    for pg in optimizer.param_groups:
        pg['lr'] = core.lr_at(stream.steps + 1)
    record = core.update(model, tokens, optimizer, weights, stream, cfg)
    seconds = core._elapsed(started, device)
    assert math.isfinite(seconds) and seconds >= 0
    record['kernel_reported_seconds'] = record['seconds']; record['seconds'] = seconds
    return record


def tail_clock(out, checkpoint_step, charged_ids=()):
    """Recover completed discarded attempts exactly once, including archive gaps.

    Archived tails remain chargeable if a crash occurs after log truncation but
    before the new checkpoint. The per-update marker closes the smaller gap
    between successful compute and writing its full update record.
    """
    charged = set(charged_ids); records = {}; malformed = False
    paths = list((out / 'recovery').glob('tail_after_*.jsonl'))
    current = out / 'updates.jsonl'
    if current.exists():
        paths.append(current)
    for path in paths:
        for line in path.read_bytes().splitlines():
            try:
                row = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                malformed = True; break
            if path == current and row['step'] <= checkpoint_step:
                continue
            key = row.get('clock_id')
            if key is None:
                raise ValueError('Discarded competitive update has no exact clock identity')
            records[key] = row
    marker_path = out / 'active_update.json'
    if marker_path.exists():
        marker = core.read(marker_path)
        if marker['step'] > checkpoint_step:
            if marker['status'] == 'COMPLETE':
                records.setdefault(marker['clock_id'], marker)
            else:
                malformed = True
    seconds, count = 0., 0
    for key, row in records.items():
        if key in charged:
            continue
        value = row.get('seconds')
        if value is None or not math.isfinite(value) or value < 0:
            raise ValueError('Recovered update tail has an unknown training clock')
        seconds += value; count += 1; charged.add(key)
    return dict(seconds=seconds, updates=count, malformed_tail=malformed, charged_ids=sorted(charged))


def train(cfg, stop=None, resume=False, started=None, config_path=None):
    assert config_path is not None
    started = time.perf_counter() if started is None else started
    core.validate_config(cfg); core.validate_data(cfg)
    maximum = cfg.get('max_steps', 12000) if cfg.get('training_budget_seconds') is not None else cfg['steps']
    stop = maximum if stop is None else stop
    assert 0 < stop <= maximum
    out = core.private_path(cfg['output_dir']); out.mkdir(parents=True, exist_ok=True)
    assert not (out / 'result.json').exists(), 'Completed endpoint must be reused'
    if resource_stop(cfg, started):
        raise RuntimeError('Resource stop before model construction')
    if not resume:
        assert not (out / 'latest_resume.pth').exists() and not (out / 'updates.jsonl').exists(), 'Use explicit --resume'
    core.seed_all(cfg['seed'])
    model, tokens = core.construct_model(cfg, with_recipe=False)
    expected_base = cfg.get('base_trainable_parameters', sum(p.numel() for p in model.parameters() if p.requires_grad))
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == expected_base
    data = core.base.data_module(cfg)
    stream = data.BalancedStream(data.read_rows(cfg['train_manifest'], ['D_fit']), cfg['seed'], cfg['logical_audio_seconds'])
    source = out / 'latest_resume.pth' if resume else Path(cfg['initial_state'])
    state = torch.load(str(source), map_location='cpu', mmap=True)
    if not resume:
        identity = initial_identity(cfg, state)
        core.base.restore_initial(state, model, stream, cfg)
    model = core.augment(model, tokens, cfg)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == cfg.get('trainable_parameters', expected_base)
    assert all(p.requires_grad and p.dtype == torch.float32 for p in model.parameters())
    generators = core.feedback.model_generators(model)
    assert not generators, 'Unexpected model-owned RNG requires explicit protocol audit'
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'],
                                 betas=tuple(cfg['model_adam_betas']), eps=cfg['model_adam_eps'])
    device = next(model.parameters()).device
    weights = core.allocation(cfg, device)
    sources = grid.sources(cfg)
    if resume:
        assert state['source_files'] == sources, 'Training code changed since checkpoint'
        start = core.restore_training(state, model, optimizer, weights, stream, cfg)
        meta = state['meta']; identity = state['initial_identity']
        tail = tail_clock(out, start, meta.get('charged_discarded_clock_ids', []))
        meta['training_seconds'] += tail['seconds']
        meta['discarded_attempt_training_seconds'] = meta.get('discarded_attempt_training_seconds', 0.) + tail['seconds']
        meta['discarded_attempt_updates'] = meta.get('discarded_attempt_updates', 0) + tail['updates']
        meta['charged_discarded_clock_ids'] = tail['charged_ids']
        if tail['malformed_tail']:
            meta['incomplete_update_clock_status'] = 'UNKNOWN_PARTIAL_UPDATE_OUTER_RECEIPT_REQUIRED'
        if cfg.get('training_budget_seconds') and meta['incomplete_update_clock_status'] != 'NO_RECORDED_PARTIAL_UPDATE':
            core.write_json(out / 'compute_clock_gap.json', dict(status='FAILED', compute_clock_status='GAP_AFTER_HARD_FAILURE',
                checkpoint_step=start, recovered_complete_update_seconds=tail['seconds'],
                reason='Unknown partial update time; budget run requires explicit review, no automatic continuation'))
            raise RuntimeError('GAP_AFTER_HARD_FAILURE: cannot resume matched-compute automatically')
        if tail['updates'] and cfg.get('training_budget_seconds') and core.completion(cfg, start, meta['training_seconds']) == 'COMPLETE':
            # Completed but unsaved attempts consume the real budget. Their
            # parameters were rolled back, so name the retained endpoint
            # explicitly rather than presenting it as the crossing update.
            meta['budget_endpoint_from_recovered_attempts'] = True
    else:
        start = 0
        meta = dict(training_seconds=0., evaluation_seconds=0., checkpoint_seconds=0., examples=0,
                    audio_seconds=0., extra_student_audio_seconds=0., phase_seconds={},
                    discarded_attempt_training_seconds=0., discarded_attempt_updates=0,
                    active_clock_scope='completed synchronous update bodies; includes input/optimizer/solver; excludes initialization/checkpoint/evaluation',
                    incomplete_update_clock_status='NO_RECORDED_PARTIAL_UPDATE')
        if core.recipe_enabled(cfg):
            import probal_recipe
            identity['recipe'] = probal_recipe.metadata(model)
            identity['augmented_initial_model_sha256'] = core.signature(model.state_dict())
    assert start <= stop
    del state; gc.collect(); core.reconcile_log(out, start)
    core.write_json(out / 'config.json', cfg)
    core.write_json(out / f'restored_{start:06d}_{time.time_ns()}.json', dict(source=str(source), step=start,
        next_step=start + 1, initial_identity=identity, config_sha256=core.config_identity(cfg),
        sampler_signature=core.signature(stream.state_dict()), rng_signature=core.signature(core.set1.rng_state()),
        controller_updates=weights.updates, training_seconds=meta['training_seconds'], resume=resume))
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)

    def save(step):
        tick = time.perf_counter()
        needed = sum(p.numel() * p.element_size() for p in model.parameters()) * 3
        assert shutil.disk_usage(out).free > needed + cfg.get('disk_reserve_bytes', 6 << 30)
        snap = core.checkpoint(model, optimizer, weights, stream, cfg, step, meta, identity, sources)
        snap['checkpoint_generation'] = str(time.time_ns())
        core.save_state(out / 'latest_resume.pth', snap)
        meta['checkpoint_seconds'] += time.perf_counter() - tick

    initialization_seconds = time.perf_counter() - started
    if not resume:
        save(0)
        grid.save_observation(model, weights, stream, cfg, 0, meta, identity, sources, 0, config_path)
    elif tail['updates'] or tail['malformed_tail']:
        # Commit reconciled attempted cost before any new update, so another
        # interruption cannot erase the billed tail or double charge it.
        save(start)
    observed = [json.loads(x)['nominal_seconds'] for x in (out / 'observations.jsonl').read_text().splitlines()]
    pending_grid = [t for t in cfg.get('time_grid_seconds', list(range(900,10801,900))) if t not in observed]
    if resume:
        assert not tail['updates'] and not tail['malformed_tail'], 'Do not join rolled-back time-to-target paths'
        assert all(json.loads(x)['step'] <= start for x in (out / 'observations.jsonl').read_text().splitlines())
    final_step = start; reason = resource_stop(cfg, started)
    terminal = core.completion(cfg, start, meta['training_seconds'])
    with (out / 'updates.jsonl').open('a') as log:
        for step in range(start + 1, stop + 1):
            if reason or terminal:
                break
            before_rng = core.signature(core.set1.rng_state()); before_sampler = core.signature(stream.state_dict())
            pre_seconds = meta['training_seconds']
            clock_id = str(time.time_ns())
            core.write_json(out / 'active_update.json', dict(status='IN_PROGRESS', step=step, clock_id=clock_id))
            rec = timed_update(model, tokens, optimizer, weights, stream, cfg)
            core.write_json(out / 'active_update.json', dict(status='COMPLETE', step=step, clock_id=clock_id,
                                                            seconds=rec['seconds']))
            assert stream.steps == step and weights.updates == core.expected_controller_updates(cfg, step)
            assert np.isfinite(rec['L_before']).all() and min(rec['L_before']) >= 0
            if rec.get('L_after') is not None:
                assert np.isfinite(rec['L_after']).all() and min(rec['L_after']) >= 0
            assert np.isfinite(rec['a']).all()
            rec.update(step=step, clock_id=clock_id, run_id=cfg['run_id'], config_id=cfg['config_id'],
                       canonical_method_id=cfg['canonical_method_id'], config_sha256=core.config_identity(cfg),
                       seed=cfg['seed'], method=cfg['method'], algorithm=cfg.get('algorithm', 'legacy'),
                       utc=core.now(), model_lr=core.lr_at(step), initial_state_sha256=identity['sha256'],
                       before_rng_sha256=before_rng, after_rng_sha256=core.signature(core.set1.rng_state()),
                       before_sampler_sha256=before_sampler, after_sampler_sha256=core.signature(stream.state_dict()),
                       controller_updates=weights.updates, pre_update_training_seconds=pre_seconds,
                       cumulative_training_seconds=pre_seconds + rec['seconds'])
            log.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + '\n'); log.flush()
            for key in ('examples', 'audio_seconds', 'extra_student_audio_seconds'):
                meta[key] += rec[key]
            meta['training_seconds'] += rec['seconds']; meta['last_update_seconds'] = rec['seconds']
            meta['last_pre_update_training_seconds'] = pre_seconds
            for key, value in rec.get('phase_seconds', {}).items():
                meta['phase_seconds'][key] = meta['phase_seconds'].get(key, 0.) + value
            grid_saved = False
            while pending_grid and meta['training_seconds'] >= pending_grid[0]:
                nominal = pending_grid.pop(0)
                assert pre_seconds < nominal, 'Grid first crossing missed'
                grid.save_observation(model, weights, stream, cfg, step, meta, identity, sources, nominal, config_path)
                grid_saved = True
            final_step = step; terminal = core.completion(cfg, step, meta['training_seconds'])
            reason = resource_stop(cfg, started)
            if step % 10 == 0:
                progress = dict(status='RUNNING', run_id=cfg['run_id'], step=step,
                                training_seconds=meta['training_seconds'], seconds_per_update=rec['seconds'])
                core.write_json(out / 'progress.json', progress); print(json.dumps(progress), flush=True)
            if step % cfg.get('rolling_save_interval', 200) == 0 or step == stop or terminal or reason or grid_saved:
                os.fsync(log.fileno()); save(step)
    complete = terminal == 'COMPLETE'
    checkpoint_path = None; checkpoint_sha = None
    if complete:
        checkpoint_path = out / 'checkpoints/endpoint.pth'; checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        if checkpoint_path.exists():
            assert checkpoint_path.stat().st_ino == (out / 'latest_resume.pth').stat().st_ino, 'Unexpected endpoint identity'
        else:
            os.link(out / 'latest_resume.pth', checkpoint_path)
        checkpoint_sha = core.sha256(checkpoint_path)
        core.write_json(checkpoint_path.parent / 'receipt.json', dict(status='COMPLETE', step=final_step,
            next_step=final_step + 1, accepted_updates=final_step, checkpoint=str(checkpoint_path),
            checkpoint_sha256=checkpoint_sha, bytes=checkpoint_path.stat().st_size, inode=checkpoint_path.stat().st_ino,
            mtime_ns=checkpoint_path.stat().st_mtime_ns, initial_identity=identity,
            config_sha256=core.config_identity(cfg), source_files=sources, training_seconds=meta['training_seconds'],
            sampler_signature=core.signature(stream.state_dict()), rng_signature=core.signature(core.set1.rng_state())))
    budget = cfg.get('training_budget_seconds')
    result = dict(status=terminal or ('RESOURCE_LIMIT_SAVED' if reason else 'FORMAL_PREFIX_COMPLETE'),
        run_id=cfg['run_id'], config_id=cfg['config_id'], step=final_step, next_step=final_step + 1,
        accepted_updates=final_step, attempt_updates=final_step - start, controller_updates=weights.updates,
        stop_condition=('TRAINING_BUDGET_REACHED_BY_RECOVERED_ATTEMPTS'
                        if complete and budget and meta.get('budget_endpoint_from_recovered_attempts') else
                        'TRAINING_BUDGET_FIRST_COMPLETE_CROSSING' if complete and budget else
                        'FIXED_UPDATES' if complete else terminal or reason or 'ENGINEERING_PREFIX'),
        stop_reason=reason, initial_identity=identity, source_files=sources, config_sha256=core.config_identity(cfg),
        endpoint_checkpoint=None if checkpoint_path is None else str(checkpoint_path), checkpoint_sha256=checkpoint_sha,
        meta=meta, training_seconds=meta['training_seconds'], consumed_training_seconds=meta['training_seconds'],
        accepted_training_seconds=meta['training_seconds'] - meta.get('discarded_attempt_training_seconds', 0.),
        recovery_clock_scope=('ACCEPTED_AND_DISCARDED_COMPLETE_UPDATE_BODIES; retained checkpoint may precede consumed-budget crossing'
                              if meta.get('discarded_attempt_updates', 0) else 'NO_DISCARDED_UPDATES'),
        training_budget_seconds=budget, cutoff_step=final_step if complete else None,
        compute_budget_status=('COMPLETE_MEASURED' if complete else terminal or 'INCOMPLETE') if budget else 'NOT_APPLICABLE',
        compute_clock_status=('GAP_AFTER_HARD_FAILURE' if meta['incomplete_update_clock_status'] !=
                              'NO_RECORDED_PARTIAL_UPDATE' else 'COMPLETE_UPDATE_CLOCKS'),
        budget_overshoot_seconds=max(0., meta['training_seconds'] - budget) if budget else 0.,
        budget_missing_seconds=max(0., budget - meta['training_seconds']) if budget else 0.,
        wall_seconds=time.perf_counter() - started, initialization_load_seconds=initialization_seconds,
        peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30 if device.type == 'cuda' else 0.,
        peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30 if device.type == 'cuda' else 0.,
        peak_cpu_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        cagrad_reference=core.CAGRAD_REFERENCE if cfg.get('algorithm') == 'cagrad' else None,
        evaluation_policy='offline dev grid; only frozen macro-selected and final test; no in-training evaluation')
    core.write_json(out / ('result.json' if complete else f'prefix_through_{final_step:06d}.json'), result)
    core.write_json(out / 'progress.json', {k: result[k] for k in ('status', 'run_id', 'step', 'stop_condition')})
    return result


