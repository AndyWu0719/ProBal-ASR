"""Six-group data interface; original ordering and BalancedStream are retained."""
import os
from pathlib import Path
from probal_paths import ROOT, read_json

def specification(name=None):
    name=name or os.environ.get('PROBAL_SET','set1')
    path=Path(name) if name.endswith('.json') else ROOT/'configs/sets'/f'{name}.json'
    spec=read_json(path)
    ids=[r['id'] for r in spec['groups']]
    if len(ids)!=6 or len(set(ids))!=6:raise ValueError('Current numerical kernels require six distinct groups')
    if spec['logical_batches_per_update']!=6:raise ValueError('Six balanced logical batches required')
    return spec

def groups(default):
    return [x['id'] for x in specification()['groups']] if os.environ.get('PROBAL_SET') else default

def languages(default):
    return {x['id']:x['language'] for x in specification()['groups']} if os.environ.get('PROBAL_SET') else default

def decode_packs(rows, target):
    """Endpoint-decode batching. Identical to gaptune_pilot.duration_packs(rows, target) when
    no utterance is longer than target; an utterance longer than target (Set2 test fleurs_ita_000376, 52.92 s >
    48.6 s) is decoded alone as an extra pack appended to its group, instead of failing duration_packs' assert.
    Training batching is not affected (the training sampler never sees such utterances)."""
    from gaptune_pilot import duration_packs
    normal = [r for r in rows if r['duration'] <= target]
    long_rows = sorted((r for r in rows if r['duration'] > target), key=lambda r: r['utt_id'])
    packs = duration_packs(normal, target)
    for r in long_rows:
        packs.setdefault(r['group_id'], []).append([r])
    return dict(sorted(packs.items())) if long_rows else packs
