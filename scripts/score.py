#!/usr/bin/env python
"""E0–E3 integer scoring of saved greedy predictions, without acoustic models."""
import argparse,csv,json,os,sys,re,time
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.dont_write_bytecode=True;sys.path[:0]=[str(R/'src'),str(R/'third_party/espnet'),str(R)]
from probal_paths import activate,output_path

def score(prediction,out,set_name='set1'):
 activate();os.environ['PROBAL_SET']=set_name
 from gaptune_metrics import score_record
 from probel_stage10_text import scored_row,aggregate
 from shared.scorer.native import native_score
 from probal_sets import specification
 spec=specification(set_name);out=output_path(out);out.mkdir(parents=True,exist_ok=True)
 raw=[json.loads(x) for x in Path(prediction).read_text().splitlines()]
 rows=[]
 for r in raw:
  # Recompute E0 text and edits, do not reuse stored integer counts.
  z=score_record(r['utt_id'],r['group_id'],r['reference'],r['hypothesis'],'gaptune_set1_v1_posttraining')
  z['duration']=r.get('duration',0);rows.append(z)
 results={}
 for profile in ['E0','E1','E2','E3']:
  if profile in ('E0','E1'):integers=[scored_row(r,profile) for r in rows]
  else:
   scored=native_score([dict(utt_id=r['group_id']+'::'+r['utt_id'],group_id=r['group_id'],reference=r['reference'],hypothesis=r['hypothesis']) for r in rows],out/profile,case_sensitive=profile=='E3',nlsyms_path=spec['nlsyms'],tokenization_backend='pinned_char_api',minimal_output=True)
   integers=[]
   for x in scored['records']:
    x['utt_id']=x['utt_id'].split('::',1)[1];x['E']=x['edits'];integers.append(x)
  with (out/(profile+'_integers.csv')).open('w') as f:
   writer=csv.DictWriter(f,['group_id','utt_id','S','D','I','N','E'],extrasaction='ignore');writer.writeheader();writer.writerows(integers)
  groups,summary=aggregate({'protocol_id':set_name},profile,integers);summary['pooled_cer']=100*summary['E']/summary['N'];results[profile]=summary
 (out/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
 # Exact follow-up Task4 strict-prefix contract: lstrip, reject multiple/unknown/misplaced tags.
 from probal_lid import strict
 languages={g['id']:g['language'] for g in spec['groups']};lid=[]
 for row in raw:
  predicted,status,other_brackets=strict(row['hypothesis'],set(languages.values()))
  lid.append(dict(utt_id=row['utt_id'],group_id=row['group_id'],status=status,other_brackets=other_brackets,expected=languages[row['group_id']],predicted=predicted,correct=predicted==languages[row['group_id']]))
 (out/'strict_prefix_lid.json').write_text(json.dumps(dict(rows=lid,correct=sum(x['correct'] for x in lid),total=len(lid)),indent=2)+'\n')
 return results
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--predictions',required=True);p.add_argument('--output',required=True);p.add_argument('--set',default='set1');a=p.parse_args();score(a.predictions,a.output,a.set)
