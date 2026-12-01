#!/usr/bin/env python
"""Strict-prefix LID, exactly the frozen follow-up Task4 parser."""
import argparse,json,sys,collections
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.dont_write_bytecode=True;sys.path.insert(0,str(R/'src'))
from probal_paths import activate,output_path
from probal_sets import specification
from probal_lid import strict
p=argparse.ArgumentParser();p.add_argument('--predictions',required=True);p.add_argument('--set',default='set1');p.add_argument('--output',required=True);a=p.parse_args();activate();spec=specification(a.set);languages={g['id']:g['language'] for g in spec['groups']};rows=[]
for line in Path(a.predictions).read_text().splitlines():
 r=json.loads(line);label,status,other=strict(r['hypothesis'],set(languages.values()));rows.append(dict(utt_id=r['utt_id'],group_id=r['group_id'],expected=languages[r['group_id']],predicted=label,status=status,other_brackets=other,correct=int(label==languages[r['group_id']])))
grouped=collections.defaultdict(list)
for r in rows:grouped[r['group_id']].append(r['correct'])
assert set(grouped)==set(languages)
summary=dict(utterances=len(rows),correct=sum(r['correct'] for r in rows),overall_accuracy_percent=100*sum(r['correct'] for r in rows)/len(rows),macro_accuracy_percent=sum(100*sum(v)/len(v) for v in grouped.values())/len(grouped),invalid=sum(r['status']!='valid' for r in rows))
out=output_path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
if out.exists():raise FileExistsError(out)
out.write_text(json.dumps(dict(summary=summary,rows=rows),indent=2)+'\n')
