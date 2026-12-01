#!/usr/bin/env python
"""Greedy CTC endpoint decode with the historical duration-pack and frame rules."""
import argparse,json,os,sys,time
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.dont_write_bytecode=True;sys.path[:0]=[str(R/'src'),str(R/'scripts'),str(R/'scripts/frozen_source'),str(R/'third_party/espnet'),str(R)]
from probal_paths import activate,read_json,output_path
p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--split',default='test');p.add_argument('--output',required=True);a=p.parse_args();activate();cfg=read_json(a.config);os.environ['PROBAL_SET']=cfg['set']
import torch,probal_competitive as core
if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError("Bind exactly one idle CUDA device")
core.validate_config(cfg);core.validate_data(cfg)
from probal_sets import specification,decode_packs
from gaptune_pilot import duration_packs,greedy
from gaptune_runtime import collate,read_manifest
from gaptune_metrics import score_record
spec=specification(cfg['set']);rows=read_manifest(spec['manifests'][a.split]);assert len(rows)==spec['split_counts'][a.split]
protocol=read_json(cfg['protocol_file']);n=protocol['numerics'];torch.backends.cudnn.deterministic=n['cudnn_deterministic'];torch.backends.cudnn.benchmark=n['cudnn_benchmark'];torch.backends.cudnn.allow_tf32=n['cudnn_tf32'];torch.backends.cuda.matmul.allow_tf32=n['matmul_tf32']
out=output_path(a.output);out.mkdir(parents=True,exist_ok=False);start=time.perf_counter();core.seed_all(cfg['seed']);model,tokens=core.construct_model(cfg)
state=torch.load(a.checkpoint,map_location='cpu',mmap=True);model.load_state_dict(state.get('model',state),strict=True);del state;model.eval();records=[]
with torch.no_grad(),(out/'utterances.jsonl').open('x') as handle:
 for group,packs in decode_packs(rows,spec['logical_audio_seconds']).items():
  for logical_id,pack in enumerate(packs):
   batch=collate(pack,tokens,'cuda:0','research');enc,lengths=model.encode(*batch[:2]);enc=enc[0] if isinstance(enc,tuple) else enc
   expected=((batch[1]-1)//320+1-1)//2-2
   assert torch.equal(lengths,expected)
   hyps=greedy(model,enc,lengths,tokens)
   for row,hyp in zip(pack,hyps):
    rec=score_record(row['utt_id'],group,row.get('research_text_lid',row['training_text']),hyp,cfg['protocol']);rec.update(duration=row['duration'],split=a.split,logical_batch=logical_id);records.append(rec);handle.write(json.dumps(rec,ensure_ascii=False)+'\n')
torch.cuda.synchronize();assert len(records)==len(rows)
(out/'receipt.json').write_text(json.dumps(dict(status='COMPLETE',checkpoint_sha256=core.sha256(a.checkpoint),prediction_sha256=core.sha256(out/'utterances.jsonl'),utterances=len(records),wall_seconds=time.perf_counter()-start),indent=2)+'\n')
