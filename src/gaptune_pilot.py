"""Bounded Stage02 research utilities on the existing author ASR model."""
import copy,hashlib,itertools,json,math,random,time
from pathlib import Path
import numpy as np
import torch
from gaptune_runtime import ROOT,STAGE,build,collate,read_manifest,safe_same
from gaptune_metrics import score_record,summarize,author_sctk
from probal_sets import groups
GROUPS=groups(['ces_commonvoice','cmn_fleurs','nan_commonvoice','pol_M-AILABS','ron_fleurs','spa_voxforge'])

def fingerprint(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_json(path,value):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);temporary=p.with_suffix(p.suffix+'.writing');temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False));temporary.replace(p)
def read_rows(path,allowed):
 rows=read_manifest(path)
 assert all(r['split'] in allowed for r in rows),'Disallowed data split (no test performance evaluation)'
 assert all(r['group_id'] in GROUPS for r in rows)
 return rows

def control_identity(rows):
 data=[{k:r.get(k) for k in ['utt_id','group_id','duration','audio_sha256','training_text','research_text_lid']} for r in sorted(rows,key=lambda r:r['utt_id'])]
 return hashlib.sha256(json.dumps(data,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def duration_packs(rows,target=50.2):
 """Fixed first-fit decreasing logical batches; deterministic retained tail."""
 packs={g:[] for g in sorted({r['group_id'] for r in rows})}
 for g in packs:
  totals=[]
  for r in sorted([r for r in rows if r['group_id']==g],key=lambda x:(-x['duration'],x['utt_id'])):
   assert r['duration']<=target
   for i,t in enumerate(totals):
    if t+r['duration']<=target+1e-8:
     packs[g][i].append(r);totals[i]+=r['duration'];break
   else:packs[g].append([r]);totals.append(r['duration'])
 return packs

class BalancedStream:
 """Independent RNG and exact balanced cycles; never q-dependent sampling."""
 def __init__(self,rows,seed,target=50.2):
  self.packs=duration_packs(rows,target);self.groups=sorted(self.packs);self.rng=np.random.RandomState(seed);self.order={g:self.rng.permutation(len(self.packs[g])).tolist() for g in self.groups};self.position={g:0 for g in self.groups};self.steps=0
 def next_update(self,logical_batches=6):
  assert logical_batches%len(self.groups)==0
  chosen=[]
  for _ in range(logical_batches//len(self.groups)):
   for g in self.rng.permutation(self.groups).tolist():
    if self.position[g]>=len(self.order[g]):self.order[g]=self.rng.permutation(len(self.packs[g])).tolist();self.position[g]=0
    i=self.order[g][self.position[g]];self.position[g]+=1;chosen.append((g,self.packs[g][i]))
  self.steps+=1;return chosen
 def pack_identity(self):return hashlib.sha256(json.dumps({g:[[r['utt_id'] for r in p] for p in self.packs[g]] for g in self.groups},sort_keys=True).encode()).hexdigest()
 def state_dict(self):return copy.deepcopy({'rng':self.rng.get_state(),'order':self.order,'position':self.position,'steps':self.steps,'groups':self.groups,'pack_identity':self.pack_identity()})
 def load_state_dict(self,d):
  assert d['groups']==self.groups and d['pack_identity']==self.pack_identity()
  self.rng.set_state(d['rng']);self.order=copy.deepcopy(d['order']);self.position=dict(d['position']);self.steps=d['steps']

def rng_state():return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
def restore_rng(d):
 random.setstate(d['python']);np.random.set_state(d['numpy']);torch.set_rng_state(d['torch'])
 if d['cuda']:torch.cuda.set_rng_state_all(d['cuda'])

class Allocation:
 def __init__(self,method,eta,alpha,rho):
  self.method=method;self.eta=eta;self.alpha=alpha;self.rho=rho;self.q=np.ones(6)/6;self.updates=0;self.last_scores=None
 def update(self,scores,mode=None,mixture=None):
  scores=np.asarray(scores,dtype=np.float64);assert scores.shape==(6,) and np.isfinite(scores).all()
  if self.method=='M0':return
  mode=mode or ('eg' if self.method in ['M1','M5'] else 'smooth')
  if mode=='eg':delta=self.eta*scores
  elif mode=='smooth':delta=self.eta*scores/(self.q+self.alpha)
  else:raise ValueError(mode)
  logits=np.log(self.q)+delta;logits-=np.max(logits);q=np.exp(logits)
  if self.method in ['M1','M2']:
   # Exponent rescaling is algebraically exact except tiny epsilon placement;
   # use the author's absolute additive epsilon before normalization when finite.
   if np.max(delta)>700:raise FloatingPointError('Unstable training-weight exponent; no silent clipping')
   direct=self.q*np.exp(delta);q=direct+1e-10
  q/=q.sum();rho=(self.rho if self.method in ['M3','M4','M5','M6'] else 0.) if mixture is None else mixture;q=(1-rho)*q+rho/6
  assert np.isfinite(q).all() and (q>0).all() and abs(q.sum()-1)<1e-10
  self.q=q;self.updates+=1;self.last_scores=scores.tolist()
 def state_dict(self):return {'method':self.method,'eta':self.eta,'alpha':self.alpha,'rho':self.rho,'q':self.q.tolist(),'updates':self.updates,'last_scores':self.last_scores,'groups':GROUPS}
 def load_state_dict(self,d):
  assert d['groups']==GROUPS and all(d[k]==getattr(self,k) for k in ['method','eta','alpha','rho'])
  self.q=np.asarray(d['q'],dtype=np.float64);self.updates=d['updates'];self.last_scores=d['last_scores'];assert self.q.shape==(6,) and np.isfinite(self.q).all() and (self.q>0).all() and abs(self.q.sum()-1)<1e-10

def raw_forward(model,batch):
 speech,lengths,target,tl,info=batch;enc,el=model.encode(speech,lengths)
 if isinstance(enc,tuple):enc=enc[0]
 expected=((lengths-1)//320+1-1)//2-2
 assert torch.equal(el,expected) and bool((el>0).all()) and bool((el<=enc.shape[1]).all())
 repeats=torch.stack([(target[i,1:int(n)]==target[i,:int(n)-1]).sum() for i,n in enumerate(tl)])
 assert bool((el>=tl+repeats).all()),f'Unalignable CTC: {info["utterance_ids"]}'
 lp=model.ctc.log_softmax(enc).float()
 losses=torch.nn.functional.ctc_loss(lp.transpose(0,1),target,el,tl,blank=0,reduction='none',zero_infinity=False)
 assert torch.isfinite(losses).all()
 return losses,enc,el,dict(info,encoder_lengths=el.tolist(),target_lengths=tl.tolist(),alignment_slack=(el-tl-repeats).tolist())

def greedy(model,enc,lengths,tokens):
 ids=model.ctc.argmax(enc);out=[]
 for row,n in zip(ids,lengths):
  collapsed=[i for i,_ in itertools.groupby(row[:int(n)].tolist()) if i!=0]
  out.append(''.join(tokens[i] for i in collapsed).replace('<space>',' ').replace('<sos/eos>',''))
 return out

def prefix_decoder(model,tokens):
 from espnet.nets.beam_search import BeamSearch
 from espnet.nets.batch_beam_search import BatchBeamSearch
 from espnet.nets.scorers.ctc import CTCPrefixScorer
 from espnet.nets.scorers.length_bonus import LengthBonus
 beam=BeamSearch(beam_size=1,weights={'decoder':0.,'ctc':1.,'lm':0.,'ngram':.9,'length_bonus':0.},scorers={'decoder':None,'ctc':CTCPrefixScorer(model.ctc,model.eos),'length_bonus':LengthBonus(len(tokens)),'ngram':None},sos=model.sos,eos=model.eos,vocab_size=len(tokens),token_list=tokens,pre_beam_score_key=None,normalize_length=False)
 beam.__class__=BatchBeamSearch;return beam.to(next(model.parameters()).device).eval()

def evaluate(model,tokens,rows,out,protocol,H=None,R=None,theta0=None,decoder='greedy',do_sctk=False,control=False,reference_id=None,execution_seconds=50.2,allow_test=False):
 """No train-state or RNG mutation; fixed logical control batches and retained tails."""
 # Stage05 explicitly opens only the frozen main-test manifest; callers validate
 # its identity. Default remains closed. Forward/batching/decoding/scoring unchanged.
 assert (allow_test and all(r['split']=='test' for r in rows)) or all(r['split'] not in ['test','test-clean','test-other'] for r in rows)
 out=Path(out);out.mkdir(parents=True,exist_ok=True);state=rng_state();training=model.training;model.eval();device=next(model.parameters()).device;start=time.monotonic();records=[];allpacks=duration_packs(rows);group_stats={};beam=prefix_decoder(model,tokens) if decoder=='prefix' else None
 try:
  with torch.no_grad():
   for g,packs in allpacks.items():
    sums=[]
    for logical_id,pack in enumerate(packs):
     total=0.
     # Deterministic execution splits preserve logical-group sums. Prefix decode
     # uses single-utterance encoder forwards as in the author's recipe.
     chunks=[[r] for r in pack] if decoder=='prefix' else execution_chunks(pack,execution_seconds)
     for chunk in chunks:
      batch=collate(chunk,tokens,str(device),'original' if protocol=='original_set1_reproduction' else 'research');loss,enc,el,info=raw_forward(model,batch);total+=float(loss.sum())
      hypotheses=['']*len(chunk) if control else greedy(model,enc,el,tokens)
      if beam is not None:
       for j,n in enumerate(el):
        result=beam(enc[j,:int(n)],maxlenratio=0.,minlenratio=0.);ids=[int(x) for x in result[0].yseq[1:-1] if int(x)!=0] if result else []
        hypotheses[j]=''.join(tokens[i] for i in ids).replace('<space>',' ').replace('<sos/eos>','')
      for j,(r,hyp) in enumerate(zip(chunk,hypotheses)):
       ref=r['recipe_text_lid'] if protocol=='original_set1_reproduction' else r.get('research_text_lid',r['training_text'])
       rec={'utt_id':r['utt_id'],'group_id':g,'duration':r['duration'],'target_length':info['target_lengths'][j],'encoder_length':info['encoder_lengths'][j],'ctc_loss':float(loss[j]),'logical_batch':logical_id,'reference_id':reference_id,'speaker_id':r.get('speaker_id'),'reference':ref,'split':r['split']}
       if control:
        rec['reference_ctc_loss' if str(reference_id).startswith('reference_') else 'current_ctc_loss']=float(loss[j])
       else:rec.update(score_record(r['utt_id'],g,ref,hyp,protocol,r.get('speaker_id')))
       records.append(rec)
      del loss,enc,el,batch
     sums.append(total)
    write_json(out/'progress.json',{'completed_group':g,'utterances':len(records),'total_utterances':len(rows),'elapsed_seconds':time.monotonic()-start})
    print(json.dumps({'evaluation':str(out),'completed_group':g,'utterances':len(records),'elapsed_seconds':time.monotonic()-start}),flush=True)
    group_stats[g]={'A':float(np.mean(sums)),'batch_sums':sums,'logical_batches':len(sums),'utterances':sum(len(p) for p in packs)}
   if device.type=='cuda':torch.cuda.synchronize()
  assert set(group_stats)==set(allpacks), 'Incomplete group CTC aggregation'
  stats={'status':'COMPLETE','protocol':protocol,'decoder':None if control else decoder,'groups_ctc':group_stats,'pooled_ctc':sum(r['ctc_loss'] for r in records)/len(records),'audio_seconds':sum(r['duration'] for r in rows),'seconds':time.monotonic()-start,'utterances':len(records),'eval_no_grad':True,'training_rng_restored':True,'reference_id':reference_id,'data_identity':control_identity(rows),'logical_audio_seconds':50.2,'execution_audio_seconds':execution_seconds,'control_batch_ids':{g:[[r['utt_id'] for r in p] for p in packs] for g,packs in allpacks.items()}}
  if not control:stats.update(summarize(records,H,R,theta0))
  with (out/'utterances.jsonl').open('w') as f:
   for rec in records:f.write(json.dumps(rec,ensure_ascii=False)+'\n')
  if do_sctk:stats['author_sctk']=author_sctk(records,out/'sctk')
  write_json(out/'metrics.json',stats)
  return stats
 finally:
  model.train(training);restore_rng(state)

def execution_chunks(pack,max_seconds):
 # Same 1e-8 tolerance as duration_packs, so every pack that duration_packs accepts is a
 # single execution chunk (Set2 had packs summing to 48.60000000000001 > 48.6). Verified 2026-10-27: no training
 # pack of Set1/3/4/5 (any split, at the set's logical target) lies in (target, target+1e-8].
 chunks=[];part=[];seconds=0.
 for r in pack:
  if part and seconds+r['duration']>max_seconds+1e-8:chunks.append(part);part=[];seconds=0.
  part.append(r);seconds+=r['duration']
 if part:chunks.append(part)
 return chunks

def load_asr(config):
 protocol=config['protocol'];vocab=ROOT/'data/manifests/gaptune_set1_v1/tokens.txt' if protocol=='gaptune_set1_v1_posttraining' else STAGE/'configs/ctc_baseline_xlsr_set_1_tokens.txt'
 model,cfg,_=build('ctc_baseline_xlsr_set_1','cuda:0',vocab)
 if config.get('initial_checkpoint'):
  state=torch.load(config['initial_checkpoint'],map_location='cpu');model.load_state_dict(state.get('model',state),strict=True);del state
 model.frontend.upstream.upstream.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
 assert sum(p.numel() for p in model.parameters() if p.requires_grad)>300_000_000
 return model,cfg['token_list']

def select_retention(trajectory):
 eligible=[x for x in trajectory if x['metrics']['Degrade_R']<=.5+1e-9]
 assert eligible
 return min(eligible,key=lambda x:(x['metrics']['H_macro_cer'],x['metrics']['R_macro_cer'],x['step']))
