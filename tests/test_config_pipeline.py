"""Configuration pipeline: make_config.py -> train.py --validate-only, with the toy hyper-parameters, on CPU."""
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
METHODS = ['ERM', 'CTC-DRO', 'CAGrad', 'FrozenLogits', 'MAFA', 'FAMO', 'FAMO-Eval', 'FAMO-K', 'FreshPaired', 'ProBal']


@pytest.fixture()
def env(tmp_path):
    e = dict(os.environ)
    e.update(PROBAL_ROOT=str(ROOT), PROBAL_OUTPUT_ROOT=str(tmp_path / 'out'), PROBAL_CACHE_ROOT=str(tmp_path / 'cache'),
             PROBAL_DATA_ROOT=str(tmp_path / 'data'), PROBAL_MODEL_ROOT=str(tmp_path / 'models'))
    e.pop('PROBAL_TMP_READY', None)
    manifest = tmp_path / 'data' / 'manifests' / 'set1'
    manifest.mkdir(parents=True)
    for name in ('D_fit.jsonl', 'dev.jsonl'):
        (manifest / name).write_text('{}\n')
    (manifest / 'tokens.txt').write_text('<blank>\n<unk>\n')
    return e


def run(args, env):
    return subprocess.run([sys.executable] + args, cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)


def make(method, env, tmp_path, hparams='configs/toy/hparams_toy.json'):
    cmd = ['scripts/make_config.py', '--encoder', 'mms', '--set', 'set1', '--method', method, '--seed', '0',
           '--protocol', 'configs/protocols/default.json', '--output', str(tmp_path / f'{method}.json')]
    if hparams:
        cmd += ['--hparams', str(hparams)]
    return run(cmd, env), tmp_path / f'{method}.json'


@pytest.mark.parametrize('method', METHODS)
def test_toy_config_is_valid(method, env, tmp_path):
    made, path = make(method, env, tmp_path)
    assert made.returncode == 0, made.stderr[-600:]
    checked = run(['scripts/train.py', '--config', str(path), '--validate-only'], env)
    assert checked.returncode == 0, checked.stderr[-600:]
    assert 'VALID_CONFIG' in checked.stdout


def test_missing_hyperparameters_are_reported(env, tmp_path):
    made, _ = make('ProBal', env, tmp_path, hparams=None)
    assert made.returncode != 0
    assert 'Hyper-parameters not set' in (made.stderr + made.stdout)


def test_out_of_range_value_is_rejected(env, tmp_path):
    h = json.loads((ROOT / 'configs/toy/hparams_toy.json').read_text())
    bad = copy.deepcopy(h); bad['S5']['xi_lr'] = 0.0
    p = tmp_path / 'bad.json'; p.write_text(json.dumps(bad))
    made, _ = make('ProBal', env, tmp_path, hparams=p)
    assert made.returncode != 0


def test_no_recipe_value_is_shipped():
    for path in [ROOT / 'configs/base.json'] + sorted((ROOT / 'configs/methods/default').glob('*.json')):
        d = json.loads(path.read_text())
        flat = dict(d); flat.update({f'mafa.{k}': v for k, v in (d.get('mafa') or {}).items()})
        for key in ('lr', 'weight_decay', 'grad_clip', 'lr_schedule', 'gamma', 'xi_lr', 'eta_q', 'alpha', 'cagrad_c', 'mafa.alpha', 'mafa.task_lr'):
            assert flat.get(key) is None, f'{path.name}: {key} must be null'
