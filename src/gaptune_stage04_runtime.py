"""Stage04 six-task update, using inherited ASR, batches, CTC and evaluation."""
import copy
import gc
import hashlib
import json
import pickle
import time

import numpy as np
import torch

from gaptune_runtime import collate
from gaptune_pilot import GROUPS, raw_forward, execution_chunks, rng_state, restore_rng


def buffer_state(model):
    return {n:b.detach().clone() for n,b in model.named_buffers()}


def restore_buffers(model,state):
    with torch.no_grad():
        buffers=dict(model.named_buffers())
        assert buffers.keys()==state.keys(), 'Mutable buffer registration changed'
        for n,value in state.items():
            assert buffers[n].shape==value.shape,(n,buffers[n].shape,value.shape)
            buffers[n].copy_(value)


def forward_state(model):return dict(rng=rng_state(),buffers=buffer_state(model))
def restore_forward_state(model,state):restore_rng(state['rng']);restore_buffers(model,state['buffers'])
def sync():torch.cuda.synchronize()
def elapsed(start):sync();return time.perf_counter()-start

def loss_one(model,batch):
    loss,enc,el,info=raw_forward(model,batch)
    assert bool((loss>=0).all()), 'Negative original CTC is an error'
    total=loss.sum()/4.
    del enc,el,loss
    return total,info


def trace_identity(items):
    return hashlib.sha256(json.dumps([(g,[r['utt_id'] for r in rows]) for g,rows in items],ensure_ascii=False).encode()).hexdigest()


class ReferenceSlot:
    """Six immutable CPU states; one frozen GPU ASR slot, no optimizer."""
    def __init__(self,model,index):
        self.model=model
        self.model.requires_grad_(False);self.model.train()
        self.states={};self.load_seconds=0.;self.cpu_parameter_bytes=0;self.index=index
        start=time.perf_counter()
        for g in GROUPS:
            ck=torch.load(index['groups'][g]['checkpoint'],map_location='cpu')
            state=ck['model'];self.states[g]=state
            self.cpu_parameter_bytes+=sum(v.numel()*v.element_size() for v in state.values())
            del ck
        self.load_seconds=time.perf_counter()-start;self.current=None
        self.fixed_buffers=buffer_state(self.model)

    def select(self,g):
        start=time.perf_counter()
        self.model.load_state_dict(self.states[g],strict=True)
        self.model.train();self.model.requires_grad_(False)
        self.fixed_buffers=buffer_state(self.model);self.current=g
        return elapsed(start)

    def score(self,batch,student_state):
        # The teacher sees identical input and random choices, but never advances student RNG.
        # Mutable teacher buffers are reset to each checkpoint before and after this call.
        current_rng=rng_state();fixed=buffer_state(self.model)
        try:
            restore_rng(student_state['rng'])
            # Fixed teacher buffers belong to its frozen checkpoint. Train-mode
            # batch statistics may be computed, but never carried into later calls.
            with torch.no_grad():value,info=loss_one(self.model,batch)
            return value.detach(),info
        finally:
            restore_buffers(self.model,fixed);restore_rng(current_rng)


def update(model,tokens,optimizer,weights,stream,config,reference=None,no_model_step=False):
    model.train();optimizer.zero_grad(set_to_none=True);start=time.perf_counter()
    logical=stream.next_update(6);items=[]
    for g,rows in logical:
        chunks=execution_chunks(rows,config['execution_audio_seconds'])
        for chunk in chunks:
            batch=collate(chunk,tokens,'cuda:0','research')
            items.append(dict(group=g,batch=batch,rows=chunk))
    method=config['method'];L=torch.zeros(6,device='cuda:0');rref=torch.zeros_like(L)
    micro=[];forward_seconds=0.;replay_seconds=0.;after_seconds=0.;reference_seconds=0.;reference_transfer_seconds=0.
    formal_before=forward_state(model)
    # S5 accumulates z*grad(log(L+eps)) once; its final shared normalization is c=sum(z/(L+eps)).
    # The inherited50.2s execution holds each logical group in one microbatch.
    if method=='S5':assert len(items)==6,'S5 optimized path requires one execution chunk per logical batch'
    z=weights.xi.softmax(-1).detach() if method!='S4' else None
    for item in items:
        g=item['group'];j=GROUPS.index(g);item['state']=forward_state(model)
        ts=time.perf_counter();value,info=loss_one(model,item['batch']);L[j]+=value.detach()
        item['before']=value.detach();item['info']=info
        if method=='S5':(z[j]*torch.log(value+weights.eps)).backward()
        elif method=='S4':(float(weights.q[j])*value).backward()
        del value;forward_seconds+=elapsed(ts)
        if method=='S6':
            if reference.current!=g:reference_transfer_seconds+=reference.select(g)
            ts=time.perf_counter();rr,_=reference.score(item['batch'],item['state']);rref[j]+=rr;reference_seconds+=elapsed(ts)
        micro.append(dict(group_id=g,utterance_ids=info['utterance_ids'],audio_seconds=info['audio_seconds'],padded_audio_seconds=info['padded_audio_seconds'],ctc_sum=float(item['before']*4),alignment_min_slack=min(info['alignment_slack'])))
    formal_after=forward_state(model)
    max_replay_abs=0.;max_replay_rel=0.
    if method=='S4':
        a=torch.as_tensor(weights.q,device=L.device,dtype=L.dtype)
        coeff=dict(z=a,a0=a,m=a,a=a);before=dict(F=L,v=torch.ones_like(L),D=L,use_gap=torch.zeros(6,dtype=torch.bool,device=L.device),gap=L)
    else:
        coeff=weights.coefficients(L,rref if method=='S6' else None);before=weights.potential(L,rref if method=='S6' else None)
        if method=='S5':
            normalizer=(z/(L+weights.eps)).sum().detach()
            for p in model.parameters():
                if p.grad is not None:p.grad.div_(normalizer)
        else:
            optimizer.zero_grad(set_to_none=True)
            ts=time.perf_counter()
            for item in items:
                restore_forward_state(model,item['state']);value,_=loss_one(model,item['batch'])
                difference=float((value.detach()-item['before']).abs());max_replay_abs=max(max_replay_abs,difference)
                max_replay_rel=max(max_replay_rel,difference/max(float(item['before'].abs()),1e-12))
                torch.testing.assert_close(value.detach(),item['before'],rtol=1e-5,atol=1e-6)
                (coeff['a'][GROUPS.index(item['group'])].detach()*value).backward();del value
            restore_forward_state(model,formal_after);replay_seconds=elapsed(ts)
    probes={n:p for n,p in model.named_parameters() if n in ['ctc.ctc_lo.weight','frontend.upstream.upstream.model.feature_extractor.conv_layers.0.conv.weight','frontend.upstream.upstream.model.encoder.layers.0.attention.q_proj.weight']}
    probe_before={n:p.detach().flatten()[:1024].clone() for n,p in probes.items()}
    ts=time.perf_counter();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),config['grad_clip'],error_if_nonfinite=True)
    if not no_model_step:optimizer.step()
    optimizer_seconds=elapsed(ts)
    probe_change={n:float((p.detach().flatten()[:1024]-probe_before[n]).norm()) for n,p in probes.items()}
    official_poststep=forward_state(model)
    La=torch.zeros_like(L);feedback={};after=before
    if method!='S4':
        ts=time.perf_counter()
        for item in items:
            restore_forward_state(model,item['state'])
            with torch.no_grad():value,_=loss_one(model,item['batch'])
            if no_model_step:torch.testing.assert_close(value,item['before'],rtol=1e-5,atol=1e-6)
            La[GROUPS.index(item['group'])]+=value.detach();del value
        restore_forward_state(model,official_poststep);after_seconds=elapsed(ts)
        after=weights.potential(La,rref if method=='S6' else None)
        if not no_model_step:feedback=weights.feedback(before['F'].detach(),after['F'].detach(),before['v'].detach())
    # xi updates consume no train randomness and never alter ASR buffers/optimizer.
    assert pickle.dumps(rng_state()['python'])==pickle.dumps(official_poststep['rng']['python'])
    assert pickle.dumps(rng_state()['numpy'])==pickle.dumps(official_poststep['rng']['numpy'])
    assert torch.equal(rng_state()['torch'],official_poststep['rng']['torch'])
    assert all(torch.equal(a,b) for a,b in zip(rng_state()['cuda'],official_poststep['rng']['cuda']))
    sync()
    def serial(x):
        if isinstance(x,torch.Tensor):return x.detach().cpu().tolist()
        if isinstance(x,dict):return {k:serial(v) for k,v in x.items()}
        return x
    record=dict(seconds=time.perf_counter()-start,logical_batches=6,execution_microbatches=len(items),microbatches=micro,
        batch_trace_sha256=trace_identity(logical),group_order=[g for g,_ in logical],L_before=L.tolist(),L_after=La.tolist() if method!='S4' else None,
        rref=rref.tolist() if method=='S6' else None,**{k:serial(coeff[k]) for k in ['z','a0','m','a']},
        potential_before=serial(before),potential_after=serial(after),feedback=serial(feedback),
        gradient_norm=float(norm),clip_triggered=bool(norm>config['grad_clip']),probe_update_l2=probe_change,
        replay_max_abs=max_replay_abs,replay_max_relative=max_replay_rel,train_rng_restored=True,
        phase_seconds=dict(before_and_S5_backward=forward_seconds,replay_and_backward=replay_seconds,after_feedback_forward=after_seconds,reference_forward=reference_seconds,reference_transfer=reference_transfer_seconds,optimizer=optimizer_seconds),
        counts=dict(gradient_student_forwards=len(items),pre_read_student_forwards=len(items) if method in ['S6','S7'] else 0,after_student_forwards=len(items) if method!='S4' else 0,reference_forwards=len(items) if method=='S6' else 0),
        audio_seconds=sum(v['audio_seconds'] for v in micro),examples=sum(len(v['utterance_ids']) for v in micro),no_model_step=no_model_step)
    record['extra_student_audio_seconds']=record['audio_seconds']*((1 if method!='S4' else 0)+(1 if method in ['S6','S7'] else 0))
    record['reference_audio_seconds']=record['audio_seconds'] if method=='S6' else 0
    return record
