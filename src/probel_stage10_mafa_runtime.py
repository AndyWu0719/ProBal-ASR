"""Full shared-parameter DGN + MGB-QP CTC port; no extra encoder views."""
import time
import numpy as np
import torch
from gaptune_pilot import GROUPS, raw_forward, greedy, execution_chunks
from gaptune_runtime import collate
from gaptune_metrics import score_record
from gaptune_stage04_runtime import elapsed, trace_identity
from probel_stage10_mafa import solve_mgb_qp

def serial(v):
 if isinstance(v,np.ndarray):return v.tolist()
 if isinstance(v,np.generic):return v.item()
 if isinstance(v,dict):return {k:serial(x) for k,x in v.items()}
 if isinstance(v,(tuple,list)):return [serial(x) for x in v]
 return v

class GradientBank:
 def __init__(self,model):
  self.parameters=[p for p in model.parameters() if p.requires_grad]
  self.sizes=[p.numel() for p in self.parameters];self.total=sum(self.sizes)
  self.device=self.parameters[0].device
  self.bank=torch.empty((6,self.total),device=self.device,dtype=torch.float32)
  self.seen=[False]*len(self.parameters)
 def capture(self,j):
  offset=0;seen=[]
  for p,n in zip(self.parameters,self.sizes):
   seen.append(p.grad is not None)
   if p.grad is None:self.bank[j,offset:offset+n].zero_()
   else:self.bank[j,offset:offset+n].copy_(p.grad.detach().reshape(-1))
   offset+=n
  self.seen=[a or b for a,b in zip(self.seen,seen)]
  assert bool(torch.isfinite(self.bank[j]).all()),'Nonfinite raw shared gradient'
 def statistics(self):
  gram=torch.zeros((6,6),device=self.device,dtype=torch.float64);norms=torch.zeros(6,device=self.device,dtype=torch.float64)
  for offset in range(0,self.total,1048576):
   part=self.bank[:,offset:offset+1048576].double()
   gram.add_(part @ part.T);norms.add_(part.abs().sum(dim=1));del part
  return gram.cpu().numpy(),norms.cpu().numpy()
 def install(self,coefficients):
  # Full unnormalized projected direction; keep original absent-gradient semantics.
  co=torch.as_tensor(coefficients,device=self.device,dtype=torch.float32)
  flat=torch.empty(self.total,device=self.device,dtype=torch.float32)
  for off in range(0,self.total,1048576):flat[off:off+1048576]=co @ self.bank[:,off:off+1048576]
  offset=0
  for p,n,seen in zip(self.parameters,self.sizes,self.seen):
   p.grad=flat[offset:offset+n].view_as(p) if seen else None;offset+=n

def update(model,tokens,optimizer,weights,stream,config):
 model.train();optimizer.zero_grad(set_to_none=True);start=time.perf_counter()
 if not hasattr(weights,'gradient_bank'):weights.gradient_bank=GradientBank(model)
 bank=weights.gradient_bank;bank.seen=[False]*len(bank.parameters)
 logical=stream.next_update(6);losses=np.zeros(6);edits=np.zeros(6,dtype=np.int64);denom=np.zeros(6,dtype=np.int64)
 micro=[];phases=dict(model_forward_backward=0.,gradient_bank_transfer=0.,training_CER_cpu=0.,gradient_norm_Gram=0.,DGN_MGB_QP_cpu=0.,direction_synthesis=0.,optimizer=0.)
 for group,rows in logical:
  chunks=execution_chunks(rows,config['execution_audio_seconds']);assert len(chunks)==1
  batch=collate(chunks[0],tokens,'cuda:0','research');j=GROUPS.index(group);optimizer.zero_grad(set_to_none=True)
  ts=time.perf_counter();raw,enc,el,info=raw_forward(model,batch);loss=raw.sum()/4.;losses[j]=float(loss.detach())
  with torch.no_grad():hyp=greedy(model,enc.detach(),el,tokens)
  loss.backward();del raw,enc,el,loss
  phases['model_forward_backward']+=elapsed(ts)
  ts=time.perf_counter();bank.capture(j);optimizer.zero_grad(set_to_none=True);phases['gradient_bank_transfer']+=elapsed(ts)
  ts=time.perf_counter()
  for row,h in zip(rows,hyp):
   ref=row.get('research_text_lid',row['training_text']);sc=score_record(row['utt_id'],group,ref,h,config['protocol'])
   edits[j]+=sc['edits'];denom[j]+=sc['reference_chars']
  phases['training_CER_cpu']+=time.perf_counter()-ts
  micro.append(dict(group_id=group,utterance_ids=info['utterance_ids'],audio_seconds=info['audio_seconds'],padded_audio_seconds=info['padded_audio_seconds'],ctc_sum=float(losses[j]*4),alignment_min_slack=min(info['alignment_slack'])))
  del batch,hyp
 assert np.all(denom>0) and np.isfinite(losses).all() and np.all(losses>0)
 ts=time.perf_counter();gram,norms=bank.statistics();phases['gradient_norm_Gram']+=elapsed(ts)
 ts=time.perf_counter();dgn=weights.step(losses,norms);cers=100*edits/denom
 anchor=sorted(range(6),key=lambda j:(-float(cers[j]),-float(dgn['loss_ratios'][j]),GROUPS[j]))[0]
 qp=solve_mgb_qp(gram,anchor,dgn['weights_after']);phases['DGN_MGB_QP_cpu']+=time.perf_counter()-ts
 ts=time.perf_counter();bank.install(qp['coefficients']);phases['direction_synthesis']+=elapsed(ts)
 ts=time.perf_counter();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),config['grad_clip'],error_if_nonfinite=True);optimizer.step();phases['optimizer']+=elapsed(ts)
 return serial(dict(seconds=elapsed(start),L_before=losses,L_after=None,a=qp['coefficients'],a_semantics='unnormalized_MGB_raw_gradient_coefficients_NOT_simplex',z=None,dgn=dgn,mgb=qp,train_cer=cers,train_edits=edits,train_reference_chars=denom,gradient_norm=float(gn),clip_triggered=bool(gn>config['grad_clip']),gradient_l1=norms,raw_gram=gram,shared_parameters=bank.total,gradient_bank_bytes=bank.bank.numel()*4,gradient_bank_device=str(bank.device),phase_seconds=phases,microbatches=micro,group_order=[g for g,_ in logical],batch_trace_sha256=trace_identity(logical),examples=sum(len(x['utterance_ids']) for x in micro),audio_seconds=sum(x['audio_seconds'] for x in micro),extra_student_audio_seconds=0.,counts=dict(gradient_student_forwards=6,after_student_forwards=0,reference_forwards=0),model_steps=1,controller_updates=weights.updates))
