"""Reconstruct the five paper splits from the user's local ML-SUPERB archive."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--set', required=True, choices=[f'set{i}' for i in range(1, 6)])
    parser.add_argument('--source-root', required=True, type=Path, help='Directory containing the corpus/language folders')
    args = parser.parse_args()
    base = Path(os.environ['PROBAL_DATA_ROOT']).resolve() / 'manifests'
    name = args.set
    spec = json.loads((ROOT / f'configs/sets/{name}.json').read_text())
    final = base / name
    if final.exists():
        raise FileExistsError(final)
    raw = base / (name + '-before-alignment') if name == 'set4' else final
    command = [sys.executable, str(ROOT / 'scripts/prepare_set.py'), '--source-root', str(args.source_root),
               '--definition', str(ROOT / f'configs/sets/{name}.source.json'), '--output', str(raw),
               '--set-output', str(base / (name + '-reconstructed.json'))]
    membership = ROOT / f'configs/sets/{name}.membership.json'
    command.extend(['--membership', str(membership)] if membership.exists() else ['--drop-train-duplicates-of-eval'])
    subprocess.run(command, check=True)
    if raw != final:
        subprocess.run([sys.executable, str(ROOT / 'scripts/filter_unalignable.py'), '--set', name,
                        '--source', str(raw), '--output', str(final)], check=True)
    for split, count in spec['split_counts'].items():
        with (final / (split + '.jsonl')).open() as handle:
            observed = sum(1 for line in handle if line.strip())
        if observed != count:
            raise ValueError(f'{name}/{split}: expected {count}, reconstructed {observed}')
    if len((final / 'tokens.txt').read_text().splitlines()) != spec['vocabulary_size']:
        raise ValueError(f'{name}: vocabulary size differs from the paper setup')
    print(final)


if __name__ == '__main__':
    main()
