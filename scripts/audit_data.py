#!/usr/bin/env python
"""Reuse the original exact overlap audit on arbitrary JSONL splits."""
import sys,json,argparse
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.dont_write_bytecode=True;sys.path.insert(0,str(R/'src'))
from probal_paths import activate,output_path
from probal_data import overlaps
p=argparse.ArgumentParser();p.add_argument('--manifest',action='append',required=True);p.add_argument('--output',required=True);a=p.parse_args();activate();rows=[json.loads(line) for f in a.manifest for line in Path(f).read_text().splitlines()];out=output_path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
if out.exists():raise FileExistsError(out)
out.write_text(json.dumps(dict(records=len(rows),exact_overlap=overlaps(rows),speaker_disjoint='NOT_ESTABLISHED'),indent=2)+'\n')
