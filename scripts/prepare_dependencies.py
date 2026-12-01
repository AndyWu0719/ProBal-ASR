"""Materialize the pinned ESPnet training, ESPnet scoring and NIST SCTK source trees."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def safe_path(path):
    rel = PurePosixPath(path)
    if rel.is_absolute() or '..' in rel.parts:
        raise ValueError(f'Invalid source path {rel}')
    return rel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives', type=Path, help='Directory containing pinned espnet.tgz and sctk.tgz')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    overrides = {p.relative_to(ROOT / 'vendor/patches') for p in (ROOT / 'vendor/patches').rglob('*') if p.is_file()}
    specs = json.loads((ROOT / 'vendor/sources.json').read_text())
    dest = ROOT / 'third_party'
    if not args.verify_only and dest.exists():
        raise FileExistsError(f'Expected a fresh source directory: {dest}')
    stage = None if args.verify_only else Path(tempfile.mkdtemp(prefix='.sources-', dir=ROOT))
    for project in ('espnet', 'sctk'):
        spec = specs[project]
        if args.archives:
            raw = (args.archives / (project + '.tgz')).read_bytes()
        else:
            url = spec['url'].replace('github.com/', 'codeload.github.com/')
            with urlopen(f"{url}/tar.gz/{spec['commit']}", timeout=120) as response:
                raw = response.read()
        with tarfile.open(fileobj=io.BytesIO(gzip.decompress(raw)), mode='r:') as archive:
            members = {m.name.partition('/')[2]: m for m in archive if m.isfile() or m.issym()}
            for name, entry in specs.items():
                if name.split('_')[0] != project:
                    continue
                for filename, expected in entry['files'].items():
                    rel = safe_path(filename)
                    patch = ROOT / 'vendor/patches' / rel
                    member = members.get(filename)
                    if name == 'espnet' and rel in overrides:
                        data = patch.read_bytes()
                    else:
                        data = archive.extractfile(member).read()
                    if hashlib.sha256(data).hexdigest() != expected:
                        raise ValueError(f'Source hash mismatch: {name}/{filename}')
                    if stage is not None:
                        out = stage / name / rel
                        out.parent.mkdir(parents=True, exist_ok=True)
                        out.write_bytes(data)
                        if member is not None and member.mode & 0o111:
                            out.chmod(0o755)
                if stage is not None:
                    (stage / name / 'TRANSFER_SOURCE.json').write_text(json.dumps(entry))
                print(f"{name}: verified {len(entry['files'])} files at {entry['commit']}")
    if stage is not None:
        stage.rename(dest)


if __name__ == '__main__':
    main()
