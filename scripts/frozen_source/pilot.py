#!/usr/bin/env python3
"""Train/evaluate the bounded Stage02 ASR pilot, using shared author model code."""
import argparse,copy,gc,json,os,random,sys,time
from pathlib import Path
import numpy as np
import torch
from gaptune_runtime import ROOT,STAGE,seed_all,now,provenance,collate
from gaptune_pilot import *

def save_weights(model,path,config,step):
 path=Path(path)
 if path.exists():raise ValueError(f'Immutable checkpoint already exists: {path}')
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.writing');torch.save({'model':model.state_dict(),'config':config,'step':step},tmp);tmp.replace(path)

def train_update(model,tokens,optimizer,allocation,stream,config):
 model.train();optimizer.zero_grad(set_to_none=True);q=allocation.q.copy();logical=stream.next_update(config['logical_batches_per_update']);group_losses={};micro=[];torch.cuda.synchronize();start=time.monotonic()
 for g,rows in logical:
  total=0.;count=0
  for chunk in execution_chunks(rows,config['execution_audio_seconds']):
   batch=collate(chunk,tokens,'cuda:0','original' if config['protocol']=='original_set1_reproduction' else 'research');losses,enc,el,info=raw_forward(model,batch);rawsum=losses.sum();multiplier=1. if config['kind']=='reference' or config['kind']=='diagnostic' else q[GROUPS.index(g)]*6
   loss=rawsum*float(multiplier)/(config['loss_divisor']*config['logical_batches_per_update']);loss.backward();total+=float(rawsum.detach());count+=len(chunk)
   micro.append({'group_id':g,'utterance_ids':info['utterance_ids'],'audio_seconds':info['audio_seconds'],'padded_audio_seconds':info['padded_audio_seconds'],'ctc_sum':float(rawsum.detach()),'alignment_min_slack':min(info['alignment_slack'])});del batch,loss,rawsum,losses,enc,el
  group_losses.setdefault(g,[]).append({'sum':total,'count':count})
 probes={n:p for n,p in model.named_parameters() if n in ['ctc.ctc_lo.weight','frontend.upstream.upstream.model.feature_extractor.conv_layers.0.conv.weight','frontend.upstream.upstream.model.encoder.layers.0.attention.q_proj.weight']}
 grads={n:float(p.grad.norm()) for n,p in probes.items()};assert all(np.isfinite(v) for v in grads.values())
 before={n:p.detach().flatten()[:1024].clone() for n,p in probes.items()};norm=torch.nn.utils.clip_grad_norm_(model.parameters(),config['grad_clip'],error_if_nonfinite=True);optimizer.step()
 changes={n:float((p.detach().flatten()[:1024]-before[n]).norm()) for n,p in probes.items()}
 if allocation.method in ['M1','M2']:
  assert set(group_losses)==set(GROUPS)
  scores=[float(np.mean([x['sum']/x['count'] if allocation.method=='M1' else x['sum'] for x in group_losses[g]])) for g in GROUPS];allocation.update(scores)
 torch.cuda.synchronize()
 return {'seconds':time.monotonic()-start,'q_used':q.tolist(),'q_over_p':(q*6).tolist(),'q_after':allocation.q.tolist(),'allocation_updates':allocation.updates,'logical_batches':len(logical),'execution_microbatches':len(micro),'microbatches':micro,'group_losses':group_losses,'gradient_norm':float(norm),'clip_triggered':bool(norm>config['grad_clip']),'probe_gradient_norms':grads,'probe_update_l2':changes,'audio_seconds':sum(x['audio_seconds'] for x in micro),'examples':sum(len(x['utterance_ids']) for x in micro)}

def checkpoint_state(model,optimizer,allocation,stream,config,step,meta,trajectory):
 return {'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':{'kind':'constant','lr':config['lr']},'allocation':allocation.state_dict(),'sampler':stream.state_dict(),'rng':rng_state(),'config':config,'step':step,'meta':meta,'trajectory':trajectory}

def validate_maturation_extension(config,previous,state):
 assert previous['status']=='COMPLETE' and previous['config']['kind']==config['kind']=='theta0'
 old=previous['config']
 assert {k:v for k,v in config.items() if k!='steps'}=={k:v for k,v in old.items() if k!='steps'}, 'Maturation may only increase the horizon, not optimizer/data/selection settings'
 assert config['steps']>old['steps'] and previous['optimizer_updates']==state['step']==old['steps'], 'Extend only a completed cap checkpoint'
 assert state['config']==old and not previous.get('maturation_extension'), 'Only one explicit maturation extension is authorized by this entry'
 assert state['trajectory'][-1]['step']==state['step'] and previous['endpoint']['step']==state['step']

def run_train(config,resume=None,extend_completed=False):
 out=Path(config['output_dir']);out.mkdir(parents=True,exist_ok=True)
 previous=json.loads((out/'result.json').read_text()) if extend_completed else None
 if extend_completed:assert resume and config['kind']=='theta0' and Path(resume).resolve()==(out/'last_resume.pth').resolve()
 if (out/'result.json').exists() and not extend_completed:raise ValueError('Completed run cannot be overwritten')
 if (out/'updates.jsonl').exists() and not resume:raise ValueError('Existing incomplete run requires explicit resume')
 seed_all(config['seed']);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 trainrows=read_rows(config['train_manifest'],['D_fit']);devrows=read_rows(config['dev_manifest'],['dev'])
 dev_manifest_sha256=fingerprint(config['dev_manifest'])
 assert dev_manifest_sha256=='8a82229b50e4c7c1af1798523e3b884078f2ea775fc60ba9cfc1f0b7d4b757ef', 'Stage01 frozen gaptune_set1_v1 dev manifest changed'
 if config['kind'] in ['reference','diagnostic']:trainrows=[r for r in trainrows if r['group_id']==config['group_id']]
 model,tokens=load_asr(config);optimizer=torch.optim.Adam(model.parameters(),lr=config['lr'],weight_decay=config['weight_decay']);allocation=Allocation(config['method'],config.get('eta_q',0.),config.get('alpha',0.),config.get('rho',0.));stream=BalancedStream(trainrows,config['seed'],config['logical_audio_seconds'])
 H=config.get('H');R=config.get('R');theta0=json.loads(Path(config['theta0_metrics']).read_text()) if config.get('theta0_metrics') else None
 start=time.monotonic();meta=provenance(argparse.Namespace(**config),config['train_manifest'],config.get('initial_checkpoint'));meta.update(pretrained_source={'repository':'facebook/wav2vec2-xls-r-300m','revision':'1a640f32ac3e39899438a2931f9924c02f080a54','local_path':str(ROOT/'models/pretrained/wav2vec2_xls_r_300m_torch21_compat')},vocabulary_sha256=fingerprint(ROOT/'data/manifests/gaptune_set1_v1/tokens.txt'),new_asr_head_initialized=config.get('initial_checkpoint') is None,dev_manifest_sha256=dev_manifest_sha256,stage_source_sha256={str(p.relative_to(STAGE)):fingerprint(p) for p in [Path(__file__),STAGE/'src/gaptune_pilot.py',STAGE/'src/gaptune_metrics.py']},status='RUNNING',protocol=config['protocol'],evidence_level='DEVELOPMENT_EXPERIMENT',trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),environment_spec_sha256=(STAGE/'reports/environment_spec_hash.txt').read_text().strip(),training_seconds=0.,evaluation_seconds=0.,control_seconds=0.,checkpoint_seconds=0.,audio_seconds=0.,examples=0,exposure_by_group={g:{'audio_seconds':0.,'examples':0,'logical_batches':0} for g in sorted({r['group_id'] for r in trainrows})})
 trajectory=[];start_step=0;controls=None;reference_A=None;scale=None
 if config['method'] in ['M3','M4','M5','M6']:
  controls=read_rows(config['control_manifest'],['C_control']);baseline=json.loads(Path(config['theta0_control_metrics']).read_text());validate_control_cache(baseline,controls,config);scale=float(np.mean([baseline['groups_ctc'][g]['A'] for g in GROUPS]));assert scale>0
  if config['method'] in ['M4','M5']:
   reference=json.loads(Path(config['reference_cache_index']).read_text());validate_reference_index(reference,baseline,controls,config);reference_A=np.array([reference['groups'][g]['A'] for g in GROUPS])
 if resume:
  state=torch.load(resume,map_location='cpu')
  if extend_completed:validate_maturation_extension(config,previous,state)
  else:assert state['config']==config,'Resume config differs'
  assert state['meta']['manifest_sha256']==meta['manifest_sha256'] and state['meta']['vocabulary_sha256']==meta['vocabulary_sha256'], 'Resume data/vocabulary bytes changed'
  validate_resume_tail(out,state);segment_provenance=copy.deepcopy(meta);model.load_state_dict(state['model'],strict=True);optimizer.load_state_dict(state['optimizer']);assert state['scheduler']=={'kind':'constant','lr':config['lr']};allocation.load_state_dict(state['allocation']);stream.load_state_dict(state['sampler']);restore_rng(state['rng']);start_step=state['step'];meta=state['meta'];trajectory=state['trajectory'];del state
  if extend_completed:
   for key in ['training_seconds','evaluation_seconds','control_seconds','audio_seconds','examples','exposure_by_group']:assert meta[key]==previous[key], 'Completed checkpoint counters differ'
   meta['checkpoint_seconds']=previous['checkpoint_seconds'] # Include the final resume-file serialization from the completed segment.
   archive=out/'completed_segments'/f"through_step_{start_step:06d}_result.json";assert not archive.exists();archive.parent.mkdir(parents=True,exist_ok=True)
   (out/'result.json').replace(archive)
   meta['maturation_extension']={'parent_result':str(archive),'start_step':start_step,'old_cap':previous['config']['steps'],'new_cap':config['steps'],'optimizer_scheduler_q_sampler_rng_restored':True,'segment_provenance':segment_provenance,'reason':'Pre-Gap maturity extension; see reports/theta0_maturation_amendment.md'}
   meta['config']=config;meta['dev_manifest_sha256']=dev_manifest_sha256
 def control_refresh(step):
  before=copy.deepcopy(allocation.state_dict());sampler_before=stream.state_dict()
  stats=evaluate(model,tokens,controls,out/'control'/f'step_{step:06d}',config['protocol'],control=True,reference_id=f"current_{config['run_id']}_{step}")
  assert before==allocation.state_dict();assert sampler_before['position']==stream.state_dict()['position'] and sampler_before['steps']==stream.steps
  current=np.array([stats['groups_ctc'][g]['A'] for g in GROUPS]);gap=None if reference_A is None else current-reference_A;scores=current/scale if config['method'] in ['M3','M6'] else np.maximum(gap/scale,0);allocation.update(scores)
  rec={'step':step,'A':current.tolist(),'reference_A':None if reference_A is None else reference_A.tolist(),'gap':None if gap is None else gap.tolist(),'s':scale,'scores':scores.tolist(),'q':allocation.q.tolist(),'q_over_p':(allocation.q*6).tolist(),'seconds':stats['seconds']};meta['control_seconds']+=stats['seconds']
  with (out/'allocation.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
 def assess(step,checkpoint):
  before=copy.deepcopy(allocation.state_dict());sampler_before=stream.state_dict();metrics=evaluate(model,tokens,devrows,out/'dev'/f'step_{step:06d}',config['protocol'],H,R,theta0)
  assert before==allocation.state_dict() and sampler_before['position']==stream.state_dict()['position'] and sampler_before['steps']==stream.steps
  meta['evaluation_seconds']+=metrics['seconds'];entry={'step':step,'checkpoint':str(checkpoint),'metrics_path':str(out/'dev'/f'step_{step:06d}'/'metrics.json'),'metrics':metrics};trajectory.append(entry);write_json(out/'trajectory.json',trajectory)
  print(json.dumps({'run':config['run_id'],'step':step,'macro_cer':metrics['macro_cer'],'H':metrics.get('H_macro_cer'),'R':metrics.get('R_macro_cer'),'dev_ctc':metrics['pooled_ctc'],'q':allocation.q.tolist()}),flush=True)
 if start_step==0:
  initial=config.get('initial_checkpoint')
  if initial is None:
   initial=out/'checkpoints/step_000000.pth';save_weights(model,initial,config,0)
  assess(0,initial)
  if controls is not None:control_refresh(0)
 torch.cuda.reset_peak_memory_stats();updates=(out/'updates.jsonl').open('a');stop_step=config['steps'];best_macro=float('inf');bad_evaluations=0
 if trajectory:
  for e in trajectory:
   if e['metrics']['macro_cer']<best_macro-.2:best_macro=e['metrics']['macro_cer'];bad_evaluations=0
   else:bad_evaluations+=1
 try:
  for step in range(start_step+1,config['steps']+1):
   record=train_update(model,tokens,optimizer,allocation,stream,config);record.update(step=step,run_id=config['run_id'],utc=now());updates.write(json.dumps(record)+'\n');updates.flush();meta['training_seconds']+=record['seconds'];meta['audio_seconds']+=record['audio_seconds'];meta['examples']+=record['examples']
   for g,details in record['group_losses'].items():meta['exposure_by_group'][g]['logical_batches']+=len(details)
   for micro in record['microbatches']:
    d=meta['exposure_by_group'][micro['group_id']];d['audio_seconds']+=micro['audio_seconds'];d['examples']+=len(micro['utterance_ids'])
   if step%10==0:write_json(out/'progress.json',meta|{'optimizer_updates':step,'q':allocation.q.tolist(),'elapsed_seconds':time.monotonic()-start});print(json.dumps({'run':config['run_id'],'step':step,'seconds':record['seconds'],'grad_norm':record['gradient_norm'],'q':allocation.q.tolist()}),flush=True)
   if controls is not None and step%config['control_interval']==0:control_refresh(step)
   if step%config['eval_interval']==0 or step==config['steps']:
    save_start=time.monotonic();checkpoint=out/'checkpoints'/f'step_{step:06d}.pth';save_weights(model,checkpoint,config,step);meta['checkpoint_seconds']+=time.monotonic()-save_start;assess(step,checkpoint)
    metrics=trajectory[-1]['metrics']
    if metrics['macro_cer']<best_macro-.2:best_macro=metrics['macro_cer'];bad_evaluations=0
    else:bad_evaluations+=1
    save_start=time.monotonic();tmp=out/'last_resume.writing';torch.save(checkpoint_state(model,optimizer,allocation,stream,config,step,meta,trajectory),tmp);tmp.replace(out/'last_resume.pth');meta['checkpoint_seconds']+=time.monotonic()-save_start
    if config['kind']=='theta0' and step>=config['min_steps'] and bad_evaluations>=config['patience_evaluations']:
     stop_step=step;meta['stop_reason']='DEV_MACRO_CER_PLATEAU_AFTER_MINIMUM';break
  meta.update(status='COMPLETE',optimizer_updates=stop_step,end_utc=now(),wall_seconds=time.monotonic()-start,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
  meta['gpu_hours']=meta['wall_seconds']/3600
  if meta.get('maturation_extension'):meta['wall_seconds_scope']='current continuation segment; accepted training/evaluation/exposure counters cover the full trajectory; total_attempt_gpu_hours includes all segments'
  if config['kind']=='theta0':selected=min(trajectory,key=lambda e:(e['metrics']['macro_cer'],e['step']))
  elif config['kind']=='reference':
   group=config['group_id'];half=[e for e in trajectory if e['step']<=config['steps']//2];key=lambda e:(e['metrics']['groups_ctc'][group]['A'],e['step']);selected=min(trajectory,key=key);meta['half_selected']=min(half,key=key)
  elif config['kind']=='diagnostic':
   # E2 measures the fixed added budget from an existing middle checkpoint.
   # Its start may already violate theta0 retention, so do not discard the
   # branch or fail its receipt through the main-method selection constraint.
   selected=trajectory[-1];meta['selection_rule']='fixed_budget_endpoint_for_control_selected_branch'
  elif H: selected=select_retention(trajectory)
  else:selected=trajectory[-1]
  meta['selected']=selected;meta['endpoint']=trajectory[-1];meta['allocation_state']=allocation.state_dict();write_json(out/'result.json',meta)
  print(json.dumps({'run':config['run_id'],'status':'COMPLETE','steps':stop_step,'selected_step':selected['step'],'gpu_hours':meta['gpu_hours']}),flush=True)
 finally:updates.close()

def validate_resume_tail(out,state):
 # Reject ambiguous crash tails. Preserve the failed attempt and explicitly
 # reconcile it before retrying; never silently truncate scientific receipts.
 updates=[json.loads(line) for line in (out/'updates.jsonl').read_text().splitlines()]
 assert [r['step'] for r in updates]==list(range(1,state['step']+1)), 'Resume requires checkpoint-aligned unique update receipts; preserve/reconcile later attempt separately'
 trajectory=json.loads((out/'trajectory.json').read_text())
 assert [e['step'] for e in trajectory]==[e['step'] for e in state['trajectory']], 'Resume trajectory extends beyond checkpoint'
 if (out/'allocation.jsonl').exists():
  controls=[json.loads(line) for line in (out/'allocation.jsonl').read_text().splitlines()]
  assert len({r['step'] for r in controls})==len(controls) and max(r['step'] for r in controls)<=state['step'], 'Resume control tail is ambiguous'
 assert all(int(p.stem.split('_')[-1])<=state['step'] for p in (out/'checkpoints').glob('step_*.pth')), 'Uncommitted checkpoint tail'

def validate_control_cache(stats,rows,config):
 assert stats['protocol']==config['protocol'] and stats['data_identity']==control_identity(rows)
 expected={g:[[r['utt_id'] for r in p] for p in packs] for g,packs in duration_packs(rows).items()}
 assert stats['control_batch_ids']==expected and stats['logical_audio_seconds']==50.2
 assert stats['eval_no_grad'] and stats['decoder'] is None and stats['reference_id']=='theta0_control'
 assert stats['source_checkpoint']==config['initial_checkpoint'] and stats['source_checkpoint_sha256']==fingerprint(config['initial_checkpoint'])
 assert stats['vocabulary_sha256']==fingerprint(ROOT/'data/manifests/gaptune_set1_v1/tokens.txt')

def validate_reference_index(index,baseline,rows,config):
 assert index['protocol']==config['protocol'] and index['data_identity']==baseline['data_identity']==control_identity(rows)
 assert index['control_manifest_sha256']==fingerprint(config['control_manifest'])
 assert index['vocabulary_sha256']==fingerprint(ROOT/'data/manifests/gaptune_set1_v1/tokens.txt')
 assert index['theta0_checkpoint']==config['initial_checkpoint'] and index['control_batch_ids']==baseline['control_batch_ids']
 assert set(index['groups'])==set(GROUPS)
 for g,item in index['groups'].items():
  stats=json.loads(Path(item['metrics_path']).read_text());subset=[r for r in rows if r['group_id']==g]
  assert stats['data_identity']==control_identity(subset) and stats['control_batch_ids'][g]==baseline['control_batch_ids'][g]
  assert stats['protocol']==config['protocol'] and stats['eval_no_grad'] and stats['decoder'] is None
  assert stats['reference_id']==item['reference_id'] and stats['groups_ctc'][g]['A']==item['A']
  assert Path(item['checkpoint']).is_file() and Path(item['training_result']).is_file()
  assert stats['source_checkpoint']==item['checkpoint'] and stats['source_checkpoint_sha256']==item['checkpoint_sha256']==fingerprint(item['checkpoint'])
  assert stats['vocabulary_sha256']==index['vocabulary_sha256']
  run=json.loads(Path(item['training_result']).read_text());assert run['status']=='COMPLETE' and run['config']['initial_checkpoint']==config['initial_checkpoint']
  assert run['config']['group_id']==g and run['config']['kind']=='reference' and run['optimizer_updates']>=item['budget_bound']
  assert item['budget_bound'] in {run['config']['steps']//2,run['config']['steps']}
  selected=run['half_selected'] if item['budget_bound']==run['config']['steps']//2 else run['selected']
  assert selected['checkpoint']==item['checkpoint'] and selected['step']<=item['budget_bound']

def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=['train','evaluate']);p.add_argument('--config',required=True);p.add_argument('--resume');p.add_argument('--extend-completed',action='store_true');a=p.parse_args();config=json.loads(Path(a.config).read_text());assert os.environ.get('GAPTUNE_GPU_INDEX') in ['0','1'] and torch.cuda.device_count()==1
 out=Path(config['output_dir']);out.mkdir(parents=True,exist_ok=True)
 if a.action=='evaluate' and ((out/'metrics.json').exists() or (out/'run_receipt.json').exists()):
  raise ValueError('Evaluation output already exists; use a fresh directory to preserve immutable control/reference evidence')
 started=time.monotonic();receipt=provenance(argparse.Namespace(**config),config.get('manifest',config.get('train_manifest')),config.get('initial_checkpoint'));receipt.update(status='RUNNING',action=a.action,resume=a.resume,extend_completed=a.extend_completed,evidence_level='DEVELOPMENT_EXPERIMENT' if a.action=='train' else 'DEVELOPMENT_EVALUATION')
 attempt=out/'attempts'/f"attempt_{time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())}_{os.getpid()}.json";write_json(attempt,receipt)
 try:
  if a.action=='train':run_train(config,a.resume,a.extend_completed)
  else:
   seed_all(config.get('seed',0));model,tokens=load_asr(config);rows=read_rows(config['manifest'],['dev','C_control'])
   if config.get('group_id'):rows=[r for r in rows if r['group_id']==config['group_id']]
   theta0=json.loads(Path(config['theta0_metrics']).read_text()) if config.get('theta0_metrics') else None
   stats=evaluate(model,tokens,rows,config['output_dir'],config['protocol'],config.get('H'),config.get('R'),theta0,config.get('decoder','greedy'),config.get('author_sctk',False),config.get('control',False),config.get('reference_id'))
   stats.update(source_checkpoint=config['initial_checkpoint'],source_checkpoint_sha256=fingerprint(config['initial_checkpoint']),vocabulary_sha256=fingerprint(ROOT/'data/manifests/gaptune_set1_v1/tokens.txt' if config['protocol']=='gaptune_set1_v1_posttraining' else STAGE/'configs/ctc_baseline_xlsr_set_1_tokens.txt'))
   write_json(out/'metrics.json',stats);receipt.update(evaluation_seconds=stats['seconds'],metrics=stats)
  receipt['status']='COMPLETE'
 except BaseException as error:
  receipt.update(status='FAILED',exception=repr(error));raise
 finally:
  receipt.update(end_utc=now(),wall_seconds=time.monotonic()-started);receipt['gpu_hours']=receipt['wall_seconds']/3600;write_json(attempt,receipt)
  if a.action=='evaluate':write_json(out/'run_receipt.json',receipt)
  elif (out/'result.json').exists():
   result=json.loads((out/'result.json').read_text());attempts=[json.loads(p.read_text()) for p in (out/'attempts').glob('*.json')]
   result['attempt_receipts']=[str(p) for p in sorted((out/'attempts').glob('*.json'))];result['total_attempt_gpu_hours']=sum(x.get('gpu_hours',0.) for x in attempts);result['unclosed_attempts']=[x['start_utc'] for x in attempts if x['status']=='RUNNING'];write_json(out/'result.json',result)
if __name__=='__main__':main()
