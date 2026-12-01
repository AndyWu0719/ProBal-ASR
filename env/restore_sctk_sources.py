#!/usr/bin/env python3
"""Check the compiled SCTK copy against the pinned source and restore files that the build regenerated.

    restore_sctk_sources.py INSTALLED_SCTK_DIR REPO_SCTK_DIR

Compiling SCTK regenerates a few files (for example src/asclite/test/config.sh). The scorer verifies every file of the pinned source
against third_party/sctk/TRANSFER_SOURCE.json, so such files are copied back from the repository and verified again.
"""
import hashlib
import json
import subprocess
import sys


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    dst, src = sys.argv[1], sys.argv[2]
    files = json.load(open(f'{src}/TRANSFER_SOURCE.json'))['files']
    bad = [rel for rel, digest in files.items() if sha(f'{dst}/{rel}') != digest]
    for rel in bad:
        if sha(f'{src}/{rel}') != files[rel]:
            sys.exit(f'the repository copy itself differs from the recorded hash: {rel}')
        subprocess.check_call(['cp', '--sparse=never', f'{src}/{rel}', f'{dst}/{rel}'])
    still = [rel for rel in bad if sha(f'{dst}/{rel}') != files[rel]]
    print(f'SCTK source re-read: {len(files)} files, restored {len(bad)} {bad[:5]}, still different {len(still)}')
    sys.exit(1 if still else 0)


if __name__ == '__main__':
    main()
