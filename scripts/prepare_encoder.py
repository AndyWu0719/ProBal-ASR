#!/usr/bin/env python
"""Download the pretrained encoders at the exact revisions used here and put them where the configurations expect them.

    python scripts/prepare_encoder.py --encoder mms  [--root $PROBAL_MODEL_ROOT/pretrained]
    python scripts/prepare_encoder.py --encoder xlsr [--root $PROBAL_MODEL_ROOT/pretrained]

mms : facebook/mms-300m at revision 4ee317ce793c53dbc041fc4376c7558292dd38dc (CC-BY-NC-4.0), copied unchanged; the sha256 of
      pytorch_model.bin is checked, and a small `asset_provenance.json` (repository, revision, size and sha256 of the weights) is written
      next to it because the MMS frontend verifies it.
xlsr: facebook/wav2vec2-xls-r-300m at revision 1a640f32ac3e39899438a2931f9924c02f080a54 (Apache-2.0). PyTorch 2.1 stores the
      weight-normalised positional convolution as parametrizations; the two legacy tensors `weight_g` and `weight_v` are renamed to
      `parametrizations.weight.original0/1` and everything is written as model.safetensors (429 tensors, values unchanged).
Existing target directories are never overwritten.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

SPECS = {
    'mms': dict(repo='facebook/mms-300m', revision='4ee317ce793c53dbc041fc4376c7558292dd38dc',
                directory='mms_300m_4ee317ce793c53dbc041fc4376c7558292dd38dc',
                files=['config.json', 'preprocessor_config.json', 'pytorch_model.bin'],
                sha256={'pytorch_model.bin': 'b20cf117906cdbe67b4bc364b4e620a0a7bd7dbe8ccf01214c1dd14e2c46f39e'}),
    'xlsr': dict(repo='facebook/wav2vec2-xls-r-300m', revision='1a640f32ac3e39899438a2931f9924c02f080a54',
                 directory='wav2vec2_xls_r_300m_torch21_compat',
                 files=['config.json', 'preprocessor_config.json', 'pytorch_model.bin'], sha256={}),
}
RENAMES = {
    'wav2vec2.encoder.pos_conv_embed.conv.weight_g': 'wav2vec2.encoder.pos_conv_embed.conv.parametrizations.weight.original0',
    'wav2vec2.encoder.pos_conv_embed.conv.weight_v': 'wav2vec2.encoder.pos_conv_embed.conv.parametrizations.weight.original1',
}
XLSR_TENSORS = 429


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--encoder', choices=sorted(SPECS), required=True)
    ap.add_argument('--root', default=None, help='default: $PROBAL_MODEL_ROOT/pretrained')
    a = ap.parse_args()
    spec = SPECS[a.encoder]
    root = Path(a.root) if a.root else Path(os.environ['PROBAL_MODEL_ROOT']) / 'pretrained'
    target = root / spec['directory']
    if target.exists():
        sys.exit(f'{target} exists; refusing to overwrite')
    from huggingface_hub import hf_hub_download
    import tempfile
    work = Path(tempfile.mkdtemp(prefix='enc-', dir=str(root.parent if root.parent.exists() else '.')))
    try:
        got = {}
        for name in spec['files']:
            got[name] = Path(hf_hub_download(spec['repo'], name, revision=spec['revision'], local_dir=str(work / 'dl')))
        for name, digest in spec['sha256'].items():
            if sha256(got[name]) != digest:
                sys.exit(f'sha256 mismatch for {name}')
        out = work / 'out'
        out.mkdir()
        for name in ('config.json', 'preprocessor_config.json'):
            data = got[name].read_bytes()
            (out / name).write_bytes(data)
        if a.encoder == 'mms':
            weights = out / 'pytorch_model.bin'
            weights.write_bytes(got['pytorch_model.bin'].read_bytes())
            # The MMS frontend (src/probel_stage10b_mms.py) refuses a directory without this receipt.
            receipt = dict(repository=spec['repo'], revision=spec['revision'], license='cc-by-nc-4.0',
                           files={'pytorch_model.bin': dict(bytes=weights.stat().st_size, sha256=sha256(weights))})
            (out / 'asset_provenance.json').write_text(json.dumps(receipt, indent=1) + '\n')
        else:
            import torch
            from safetensors.torch import save_file
            state = torch.load(str(got['pytorch_model.bin']), map_location='cpu')
            missing = [k for k in RENAMES if k not in state]
            if missing:
                sys.exit(f'unexpected checkpoint layout, missing {missing}')
            renamed = {RENAMES.get(k, k): v.contiguous() for k, v in state.items()}
            if len(renamed) != XLSR_TENSORS:
                sys.exit(f'expected {XLSR_TENSORS} tensors, found {len(renamed)}')
            save_file(renamed, str(out / 'model.safetensors'), metadata={'format': 'pt'})
        root.mkdir(parents=True, exist_ok=True)
        for p in out.iterdir():       # re-read every written file once
            sha256(p)
        out.rename(target)
        print(f'prepared {target}')
    finally:
        import shutil
        shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    main()
