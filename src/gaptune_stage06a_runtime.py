"""Three Stage06A update paths on the unchanged author ASR and sampler."""
import json,time
import numpy as np
import torch
from gaptune_runtime import collate
from gaptune_pilot import GROUPS,execution_chunks,rng_state
from gaptune_stage04_runtime import forward_state,restore_forward_state,loss_one,elapsed,trace_identity
from gaptune_stage04_weights import FamoWeights

VERSION='stage06a_view_risk_v1'
def serial(x):
    if isinstance(x,torch.Tensor):return x.detach().cpu().tolist()
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,dict):return {k:serial(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [serial(v) for v in x]
    return x

def raw_scores(model,batch):
    """Identical original encode/CTC arithmetic; expose the one log_probs tensor."""
    speech,lengths,target,tl,info=batch;enc,el=model.encode(speech,lengths)
    if isinstance(enc,tuple):enc=enc[0]
    expected=((lengths-1)//320+1-1)//2-2
    assert torch.equal(el,expected) and bool((el>0).all()) and bool((el<=enc.shape[1]).all())
    repeats=torch.stack([(target[i,1:int(n)]==target[i,:int(n)-1]).sum() for i,n in enumerate(tl)])
    assert bool((el>=tl+repeats).all()),f'Unalignable CTC {info["utterance_ids"]}'
    lp=model.ctc.log_softmax(enc).float()
    losses=torch.nn.functional.ctc_loss(lp.transpose(0,1),target,el,tl,blank=0,reduction='none',zero_infinity=False)
    assert bool(torch.isfinite(losses).all() and (losses>=0).all())
    return losses.sum()/4.,lp,el,dict(info,encoder_lengths=el.tolist(),target_lengths=tl.tolist(),alignment_slack=(el-tl-repeats).tolist())

def make_weights(cfg):
    return None if cfg['method']=='Risk-Uniform' else FamoWeights('S5',device='cuda:0',gamma=cfg['gamma'],lr=cfg['xi_lr'],eps=cfg['eps'])

def update(model,tokens,opt,alloc,stream,cfg,step,lam=0.,no_model_step=False,identical_view=False,diagnostic=False):
    model.train();opt.zero_grad(set_to_none=True);start=time.perf_counter()
    logical=stream.next_update(6);items=[]
    for g,rows in logical:
        chunks=execution_chunks(rows,cfg['execution_audio_seconds'])
        assert len(chunks)==1,'Frozen50.2s logical group must remain one execution chunk; no per-micro inverse weighting'
        items.append(dict(group=g,rows=rows,batch=collate(rows,tokens,'cuda:0','research')))
    phase=dict(acoustic_forward=0.,backward=0.,cv_noise=0.,cv_before=0.,candidate_search=0.,risk_rescore=0.,risk_gradient_diagnostic=0.,optimizer=0.,famo_after=0.,cv_same_after_diagnostic=0.,task_feedback=0.)
    riskmode=cfg['method'].startswith('Risk-');famo=alloc is not None
    if riskmode:
        from gaptune_stage06a_risk import prepare_candidates,risk_from_log_probs
    else:
        from gaptune_stage06a_view import make_noise_view
    z=alloc.xi.detach().softmax(-1) if famo else torch.full((6,),1/6,device='cuda:0')
    L=torch.zeros(6,device='cuda:0');R=torch.zeros_like(L);J=torch.zeros_like(L);Bbefore=torch.zeros_like(L)
    for item in items:
        g=item['group'];j=GROUPS.index(g);item['state']=forward_state(model);ts=time.perf_counter()
        if riskmode:
            l,lp,el,info=raw_scores(model,item['batch']);phase['acoustic_forward']+=elapsed(ts)
            ts=time.perf_counter();records,search_timing=prepare_candidates(lp.detach(),el,item['batch'][2],item['rows'],tokens)
            phase['candidate_search']+=elapsed(ts);item['candidates']=records;item['search_timing']=search_timing
            ts=time.perf_counter();r,diag=risk_from_log_probs(lp,el,records);phase['risk_rescore']+=elapsed(ts)
            item['risk_before']=serial(diag);value=l+lam*r;R[j]=r.detach()
            if diagnostic and step==1:
                ts=time.perf_counter()
                gl,=torch.autograd.grad(l,lp,retain_graph=True);gr,=torch.autograd.grad(r,lp,retain_graph=True)
                assert bool(torch.isfinite(gl).all() and torch.isfinite(gr).all())
                item['risk_gradient_lp']=dict(ctc_l2=float(gl.norm()),risk_l2=float(gr.norm()),scaled_risk_l2=float((lam*gr).norm()),space='original log_probs tensor, not full parameter gradient',lambda_value=lam)
                del gl,gr;phase['risk_gradient_diagnostic']+=elapsed(ts)
            del lp,el
        else:
            l,info=loss_one(model,item['batch']);value=l;phase['acoustic_forward']+=elapsed(ts)
        assert bool(torch.isfinite(value) and value>=0)
        L[j]=l.detach();J[j]=value.detach();item['info']=info
        ts=time.perf_counter()
        if famo:(z[j]*torch.log(value+cfg['eps'])).backward()
        else:(value/6.).backward()
        del value,l
        if riskmode:del r
        phase['backward']+=elapsed(ts)
        if not riskmode:
            official=forward_state(model);batch=item['batch']
            ts=time.perf_counter()
            if identical_view:bwave=batch[0];snr=[]
            else:bwave,snr=make_noise_view(batch[0],batch[1],item['rows'],experiment_seed=cfg['seed'],global_step=step,group_id=g,snr_db=cfg['view_snr_db'])
            phase['cv_noise']+=elapsed(ts)
            item['B']=(bwave,*batch[1:]);item['snr']=snr
            ts=time.perf_counter()
            try:
                restore_forward_state(model,item['state'])
                with torch.no_grad():bv,_=loss_one(model,item['B'])
                Bbefore[j]=bv.detach();del bv
                if identical_view:torch.testing.assert_close(Bbefore[j],L[j],rtol=1e-5,atol=1e-6)
            finally:restore_forward_state(model,official)
            phase['cv_before']+=elapsed(ts)
    a=(z/(J+cfg['eps']));a=a/a.sum() if famo else z
    if famo:
        C=(z/(J+cfg['eps'])).sum().detach()
        for p in model.parameters():
            if p.grad is not None:p.grad.div_(C)
    ts=time.perf_counter();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['grad_clip'],error_if_nonfinite=True)
    if not no_model_step:opt.step()
    phase['optimizer']+=elapsed(ts);official=forward_state(model)
    La=torch.zeros_like(L);Ra=torch.zeros_like(L);Ja=torch.zeros_like(L);Ba=torch.zeros_like(L);same=torch.zeros_like(L);feedback={}
    if famo:
        ts=time.perf_counter()
        try:
            for item in items:
                j=GROUPS.index(item['group']);restore_forward_state(model,item['state'])
                with torch.no_grad():
                    if riskmode:
                        la,lp,el,_=raw_scores(model,item['batch']);ra,diaga=risk_from_log_probs(lp,el,item['candidates']);ja=la+lam*ra
                        La[j]=la;Ra[j]=ra;Ja[j]=ja;item['risk_after']=serial(diaga)
                        if no_model_step:torch.testing.assert_close(ja,J[j],rtol=1e-5,atol=1e-6)
                        del la,ra,ja,lp,el
                    else:
                        ba,_=loss_one(model,item['B']);Ba[j]=ba
                        if no_model_step:torch.testing.assert_close(ba,Bbefore[j],rtol=1e-5,atol=1e-6)
                        del ba
        finally:restore_forward_state(model,official)
        phase['famo_after']+=elapsed(ts)
        if not riskmode and diagnostic:
            ts=time.perf_counter()
            try:
                for item in items:
                    restore_forward_state(model,item['state'])
                    with torch.no_grad():sa,_=loss_one(model,item['batch'])
                    same[GROUPS.index(item['group'])]=sa;del sa
            finally:restore_forward_state(model,official)
            phase['cv_same_after_diagnostic']+=elapsed(ts)
        before=J if riskmode else Bbefore;after=Ja if riskmode else Ba
        ts=time.perf_counter()
        if not no_model_step:feedback=alloc.feedback((before+cfg['eps']).log(),(after+cfg['eps']).log(),1/(J+cfg['eps']))
        phase['task_feedback']+=elapsed(ts)
    from probal_signature import signature
    assert signature(rng_state())==signature(official['rng']),'Extra forwards advanced training RNG'
    assert all(torch.equal(v,dict(model.named_buffers())[k]) for k,v in official['buffers'].items()),'Extra forwards mutated model buffers'
    micro=[dict(group_id=x['group'],utterance_ids=x['info']['utterance_ids'],audio_seconds=x['info']['audio_seconds'],padded_audio_seconds=x['info']['padded_audio_seconds'],ctc_sum=float(L[GROUPS.index(x['group'])]*4),alignment_min_slack=min(x['info']['alignment_slack'])) for x in items]
    audio=sum(x['audio_seconds'] for x in micro)
    out=dict(step=step,seconds=elapsed(start),group_order=[g for g,_ in logical],batch_trace_sha256=trace_identity(logical),logical_batches=6,execution_microbatches=6,microbatches=micro,a=a.tolist(),z=z.tolist(),L_before=L.tolist(),R_before=R.tolist() if riskmode else None,J_before=J.tolist(),L_after=La.tolist() if riskmode and famo else None,R_after=Ra.tolist() if riskmode and famo else None,J_after=Ja.tolist() if riskmode and famo else None,feedback=serial(feedback),phase_seconds=phase,gradient_norm=float(norm),clip_triggered=bool(norm>cfg['grad_clip']),audio_seconds=audio,examples=sum(len(x['utterance_ids']) for x in micro),train_rng_restored=True,model_buffers_restored=True,no_model_step=no_model_step,lambda_value=lam if riskmode else None,extra_student_audio_seconds=audio*((1 if famo else 0)+(1 if not riskmode else 0)+(1 if not riskmode and diagnostic else 0)))
    if riskmode:
        out['risk_diagnostics']={x['group']:dict(before=x['risk_before'],after=x.get('risk_after'),search=x['search_timing']) for x in items}
        if any('risk_gradient_lp' in x for x in items):out['risk_gradient_lp']={x['group']:x['risk_gradient_lp'] for x in items}
        if diagnostic:out['candidate_sample']={x['group']:x['candidates'][:1] for x in items}
    else:
        out.update(L_B_before=Bbefore.tolist(),L_B_after=Ba.tolist(),snr=[r for x in items for r in x['snr']],delta_cross=((Bbefore+cfg['eps']).log()-(Ba+cfg['eps']).log()).tolist())
        if diagnostic:
            ds=(L+cfg['eps']).log()-(same+cfg['eps']).log();dc=(Bbefore+cfg['eps']).log()-(Ba+cfg['eps']).log()
            out.update(L_A_after_diagnostic=same.tolist(),delta_same=ds.tolist(),feedback_sign_disagreement=(ds.sign()!=dc.sign()).tolist())
    return serial(out)
