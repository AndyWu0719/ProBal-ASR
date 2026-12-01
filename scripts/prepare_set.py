#!/usr/bin/env python
"""Build a new six-group set from official ML-SUPERB transcript lists; no audio conversion."""
import argparse,sys,json,collections
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.dont_write_bytecode=True;sys.path.insert(0,str(R/'src'))
from probal_paths import activate,read_json,roots,output_path
from probal_data import audio_record,research_normalize,recipe_normalize,split_source_key,write_protocol,write_jsonl,dump,overlaps
p=argparse.ArgumentParser();p.add_argument('--definition',required=True);p.add_argument('--source-root',required=True);p.add_argument('--output',required=True);p.add_argument('--set-output',required=True)
p.add_argument('--membership',type=Path,help='Official source line membership for Set1 or Set5');p.add_argument('--drop-train-duplicates-of-eval',action='store_true',help='drop D_fit rows whose audio bytes equal a dev/test row (official lists contain such duplicates); dev/test unchanged; dropped rows written to excluded_cross_split_duplicates.jsonl')
a=p.parse_args();activate();d=read_json(a.definition);out=Path(a.output).resolve()
if not any(out.is_relative_to(roots()[k]) for k in ('PROBAL_OUTPUT_ROOT','PROBAL_DATA_ROOT')):raise ValueError('Use PROBAL_OUTPUT_ROOT or PROBAL_DATA_ROOT for manifests')
membership=json.loads(a.membership.read_text()) if a.membership else None
out.mkdir(parents=True,exist_ok=False);setout=Path(a.set_output)
if setout.exists():raise FileExistsError(setout)
root=Path(a.source_root).resolve();data_root=roots()['PROBAL_DATA_ROOT'];assert root.is_relative_to(data_root)
rows=[];excluded=[];groups=[]
for i,g in enumerate(d['groups']):
 matches=[x for x in root.glob(g['directory_glob']) if (x/'transcript_1h_train.txt').is_file()]
 if len(matches)!=1:raise ValueError('Expected exactly one official corpus directory for '+g['language']+': '+str(matches))
 folder=matches[0];lang=g['language'];corpus=folder.parent.name;group=lang+'_'+corpus;groups.append(dict(id=group,language=lang,corpus=corpus,group_index=i,paper_corpus=g['corpus']))
 for split,name in [('D_fit','transcript_1h_train.txt'),('dev','transcript_10min_dev.txt'),('test','transcript_10min_test.txt')]:
  source=folder/name
  selection={n:part for part,indices in membership[group][name].items() for n in indices} if membership else None
  for line,text in enumerate(source.read_text().splitlines(),1):
   if selection is not None and line not in selection:continue
   assigned=selection[line] if selection is not None else split
   utt,source_id,raw=text.strip().split(maxsplit=2);audio=folder/'wav'/(utt+'.wav');info=audio_record(audio)
   if not info['audio_readable']:raise ValueError(str(audio))
   normalized=research_normalize(raw);row=dict(utt_id=utt,audio_path=str(audio.relative_to(data_root)),raw_text=raw,normalized_text=normalized,training_text=f'[{lang}] {normalized}',research_text_lid=f'[{lang}] {normalized}',recipe_text_lid=f'[{lang}] {recipe_normalize(raw)}',language=lang,corpus=corpus,group_id=group,group_index=i,split=assigned,original_split='train' if split=='D_fit' else split,speaker_id=None,prompt_id=None,source_id=source_id,split_source_key=split_source_key(corpus,source_id),source_manifest=str(source.relative_to(data_root)),source_line=line,source_revision=d['source_revision'],**info)
   if selection is None and split!='test' and not .1<info['duration']<20:excluded.append(row)
   else:rows.append(row)
if a.drop_train_duplicates_of_eval:
 evaluation={r['audio_sha256'] for r in rows if r['split']!='D_fit'};dropped=[r for r in rows if r['split']=='D_fit' and r['audio_sha256'] in evaluation]
 rows=[r for r in rows if not (r['split']=='D_fit' and r['audio_sha256'] in evaluation)];write_jsonl(out/'excluded_cross_split_duplicates.jsonl',dropped)
write_protocol(out,rows);write_jsonl(out/'excluded_by_recipe.jsonl',excluded)
checks=overlaps(rows)
if any(x['unique_overlap'] and 'D_fit' in (x['split_a'],x['split_b']) for x in checks['audio_sha256']):raise ValueError('Exact cross-split audio overlap; retained report, no configuration admitted')
characters=collections.Counter(c for r in rows if r['split']=='D_fit' for c in r['normalized_text'] if c!=' ');labels=['['+g['language']+']' for g in groups];tokens=['<blank>','<unk>','<space>']+labels+sorted(characters)+['<sos/eos>'];assert len(tokens)==len(set(tokens))
(out/'tokens.txt').write_text('\n'.join(tokens)+'\n');(out/'nlsyms.txt').write_text('\n'.join(labels)+'\n');dump(out/'group_map.json',{g['id']:dict(index=g['group_index'],language=g['language'],corpus=g['corpus']) for g in groups})
if membership:
 for asset in ('tokens.txt','nlsyms.txt','group_map.json'):
  (out/asset).write_bytes((R/'configs/vocab'/d['name']/asset).read_bytes())
 tokens=(out/'tokens.txt').read_text().splitlines()
 expected=read_json(R/'configs/sets'/(d['name']+'.json'))['split_counts']
 if dict(collections.Counter(r['split'] for r in rows))!=expected:raise ValueError('Source split counts differ from the paper')
spec=dict(name=d['name'],groups=groups,logical_audio_seconds=d['logical_audio_seconds'],execution_audio_seconds=d['logical_audio_seconds'],logical_batches_per_update=6,train_split='D_fit',manifests={s:str(out/(s+'.jsonl')) for s in sorted({r['split'] for r in rows})},split_counts=dict(collections.Counter(r['split'] for r in rows)),tokens=str(out/'tokens.txt'),nlsyms=str(out/'nlsyms.txt'),group_map=str(out/'group_map.json'),vocabulary_size=len(tokens));dump(setout,spec);print(setout)
