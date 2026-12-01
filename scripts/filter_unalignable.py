#!/usr/bin/env python
"""Derive a training manifest without CTC-unalignable utterances (run-v6, 2026-10-27; docs/00 item 68).

  filter_unalignable.py --set set4 --source DIR --output DIR      write DIR (refuses to overwrite)
  filter_unalignable.py --set set2 --source DIR --check           report only

Rule (applied to every new set, D_fit only; dev/test are never changed): drop a training utterance when the
encoder frame count of the training forward cannot hold its CTC target, exactly as asserted by
gaptune_pilot.raw_forward: el = ((n-1)//320+1-1)//2-2 (n = 16 kHz samples as loaded by gaptune_runtime.load_audio)
must be >= len(target ids) + adjacent repeats (research targets, the set's own tokens.txt). The rule does not use
CER, text difficulty, or any model output. Output: same files as the source (byte copies), D_fit.jsonl and
all.jsonl without the dropped lines (other lines byte-identical, order kept), excluded_unalignable.jsonl and
derivation.json (rule, counts, sha256 of every input and output file).
"""
import argparse, hashlib, json, os, shutil, sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / 'src'), str(R / 'third_party/espnet')]
from probal_paths import activate
activate()
import soundfile as sf
import gaptune_runtime as rt

COPY = ['dev.jsonl', 'test.jsonl', 'tokens.txt', 'nlsyms.txt', 'group_map.json', 'excluded_by_recipe.jsonl']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def frames(row):
    info = sf.info(rt.audio_path(row))
    n = info.frames if info.samplerate == 16000 and info.channels >= 1 else rt.load_audio(row).numel()
    return ((n - 1) // 320 + 1 - 1) // 2 - 2


def check(row, tokens):
    ids = rt.target_ids(row, tokens, 'research')[0]
    rep = sum(1 for a, b in zip(ids[1:], ids[:-1]) if a == b)
    el = frames(row)
    return el >= len(ids) + rep, dict(utt_id=row['utt_id'], group_id=row['group_id'], duration=row['duration'], encoder_frames=el,
                                       target_length=len(ids), adjacent_repeats=rep, required_frames=len(ids) + rep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True); ap.add_argument('--source', required=True)
    g = ap.add_mutually_exclusive_group(required=True); g.add_argument('--output'); g.add_argument('--check', action='store_true')
    a = ap.parse_args()
    src = Path(a.source).resolve(); tokens = (src / 'tokens.txt').read_text().splitlines()
    lines = (src / 'D_fit.jsonl').read_bytes().splitlines(keepends=True)
    keep, drop = [], []
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        ok, rec = check(row, tokens)
        (keep if ok else drop).append((line, rec))
    print(f'{a.set}: D_fit {len(keep) + len(drop)} -> {len(keep)} (dropped {len(drop)})', [r['utt_id'] for _, r in drop])
    if a.check:
        return
    out = Path(a.output).resolve()
    if out.exists():
        sys.exit(f'refusing to overwrite {out}')
    tmp = out.with_name(out.name + f'.writing.{os.getpid()}'); tmp.mkdir(parents=True)
    dropped = {r['utt_id'] for _, r in drop}
    (tmp / 'D_fit.jsonl').write_bytes(b''.join(line for line, _ in keep))
    all_lines = (src / 'all.jsonl').read_bytes().splitlines(keepends=True)
    kept_all = [x for x in all_lines if not (x.strip() and json.loads(x)['utt_id'] in dropped)]
    assert len(all_lines) - len(kept_all) == len(dropped)
    (tmp / 'all.jsonl').write_bytes(b''.join(kept_all))
    for name in COPY:
        if (src / name).exists():
            shutil.copyfile(src / name, tmp / name)
    with open(tmp / 'excluded_unalignable.jsonl', 'w') as f:
        for _, r in drop:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    for name in COPY:
        if (src / name).exists():
            assert sha(src / name) == sha(tmp / name), name
    deriv = dict(set=a.set, source=str(src), rule=__doc__.split('Rule ')[1].split('Output:')[0].strip(),
                 counts=dict(source_D_fit=len(keep) + len(drop), D_fit=len(keep), dropped=len(drop)),
                 dropped=[r for _, r in drop], source_sha256={p.name: sha(p) for p in sorted(src.glob('*')) if p.is_file()},
                 output_sha256={p.name: sha(p) for p in sorted(tmp.glob('*')) if p.is_file()},
                 tool=str(Path(__file__).resolve()), tool_sha256=sha(__file__))
    (tmp / 'derivation.json').write_text(json.dumps(deriv, indent=1, ensure_ascii=False) + '\n')
    os.replace(tmp, out)
    print('wrote', out)


if __name__ == '__main__':
    main()
