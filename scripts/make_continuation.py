"""Compose a fixed-update continuation from a completed ERM or CTC-DRO parent."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from probal_protocol import validate


def digest(path):
    with path.open('rb') as file:
        h = hashlib.sha256()
        for block in iter(lambda: file.read(1024 * 1024), b''):
            h.update(block)
        return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-config', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in ('', '.', '..'):
        raise ValueError('Expected a unique directory name')
    cfg = json.loads(args.parent_config.read_text())
    if cfg['steps'] != 4000 or cfg.get('start_step') or cfg['method'] not in ('M0', 'M2'):
        raise ValueError('Expected a 4000-update ERM or CTC-DRO parent')
    root = Path(cfg['output_dir'])
    receipt = root / 'checkpoints/receipt.json'
    endpoint = root / 'checkpoints/endpoint.pth'
    log = root / 'updates.jsonl'
    rec = json.loads(receipt.read_text())
    result = json.loads((root / 'result.json').read_text())
    identity = {k: v for k, v in cfg.items() if k not in ('max_command_seconds', 'stop_file')}
    config_hash = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if not all(x['status'] == 'COMPLETE' and x['step'] == 4000 and x['config_sha256'] == config_hash
               for x in (result, rec)):
        raise ValueError('Parent identity or completion status differs from the config')
    if digest(endpoint) != rec['checkpoint_sha256'] or rec['checkpoint_sha256'] != result['checkpoint_sha256']:
        raise ValueError('Endpoint differs from its receipt')
    cfg['parent_full_state'] = dict(path=str(endpoint), sha256=rec['checkpoint_sha256'], receipt=str(receipt),
                                    run_id=cfg['run_id'], config_sha256=config_hash,
                                    updates_log=str(log), updates_log_sha256=digest(log))
    dest = Path(os.environ['PROBAL_OUTPUT_ROOT']).resolve() / args.run_id
    if dest.exists():
        raise FileExistsError(dest)
    cfg.update(run_id=args.run_id, config_id=args.run_id, start_step=4000, steps=4900, output_dir=str(dest),
               protocol_file=str(ROOT / 'configs/protocols/continuation.json'))
    validate(cfg)
    with args.output.open('x') as file:
        json.dump(cfg, file, indent=2)


if __name__ == '__main__':
    main()
