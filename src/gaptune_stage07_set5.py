"""Isolated Set5 identities, loading, scoring/evaluation and six-group updates.

Shared pure ASR/CTC, FAMO and view functions are reused; no Set1 module global is
modified. This is a data/label adaptation, not a new weighting algorithm.
"""
import argparse, copy, gc, json, math, time
from pathlib import Path
import numpy as np
import torch
from gaptune_runtime import ROOT, STAGE, build, collate, read_manifest
from gaptune_pilot import (BalancedStream, duration_packs, execution_chunks, raw_forward,
    greedy, rng_state, restore_rng, write_json, fingerprint, control_identity,
    Allocation as OriginalAllocation)
from gaptune_stage04_runtime import (forward_state, restore_forward_state, loss_one,
    elapsed, trace_identity)
from gaptune_stage04_weights import FamoWeights
from gaptune_stage06a_view import make_noise_view
from gaptune_stage06a_runtime import serial
from gaptune_stage07_set5_metrics import score_record, summarize

VERSION='stage07_set5_extension_v1'
PROTOCOL='gaptune_stage07_set5_v1'
from probal_sets import groups
GROUPS=groups(['deu_voxforge','eng_voxforge','heb_fleurs','jpn_fleurs','rus_fleurs','spa_fleurs'])


def read_rows(path, allowed):
    rows=read_manifest(path)
    assert all(r['split'] in allowed for r in rows)
    assert all(r['group_id'] in GROUPS for r in rows)
    return rows


class Allocation(OriginalAllocation):
    def state_dict(self):
        state=super().state_dict();state['groups']=GROUPS;return state
    def load_state_dict(self,state):
        assert state['groups']==GROUPS
        assert all(state[k]==getattr(self,k) for k in ['method','eta','alpha','rho'])
        q=np.asarray(state['q'],dtype=np.float64)
        assert q.shape==(6,) and np.isfinite(q).all() and (q>0).all() and abs(q.sum()-1)<1e-10
        self.q=q;self.updates=int(state['updates']);self.last_scores=state['last_scores']


def load_asr(config):
    assert config['protocol']==PROTOCOL
    model,acfg,_=build('ctc_baseline_xlsr_set_1','cuda:0',Path(config['tokens_path']))
    if config.get('initial_checkpoint'):
        checkpoint=torch.load(config['initial_checkpoint'],map_location='cpu')
        model.load_state_dict(checkpoint.get('model',checkpoint),strict=True);del checkpoint
    model.frontend.upstream.upstream.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    assert len(acfg['token_list'])==config['vocabulary_size']
    return model,acfg['token_list']


def evaluation_forward(model,batch):
    """Decode every evaluation utterance, even when its target has zero CTC mass.

    Training still uses the unchanged strict raw_forward. An impossible target
    has +infinity diagnostic NLL; it is neither a missing CER sample nor zero loss.
    All other nonfinite outputs/losses remain errors.
    """
    assert not model.training and not torch.is_grad_enabled()
    speech,lengths,target,tl,info=batch
    enc,el=model.encode(speech,lengths)
    if isinstance(enc,tuple):enc=enc[0]
    expected=((lengths-1)//320+1-1)//2-2
    assert torch.equal(el,expected) and bool((el>0).all()) and bool((el<=enc.shape[1]).all())
    repeats=torch.stack([(target[i,1:int(n)]==target[i,:int(n)-1]).sum() for i,n in enumerate(tl)])
    slack=el-tl-repeats;alignable=slack>=0
    lp=model.ctc.log_softmax(enc).float();assert bool(torch.isfinite(lp).all())
    losses=torch.nn.functional.ctc_loss(lp.transpose(0,1),target,el,tl,blank=0,reduction='none',zero_infinity=False)
    assert bool((torch.isfinite(losses[alignable]) & (losses[alignable]>=0)).all())
    assert bool(torch.isposinf(losses[~alignable]).all())
    return losses,enc,el,dict(info,encoder_lengths=el.tolist(),target_lengths=tl.tolist(),
        alignment_slack=slack.tolist(),ctc_alignable=alignable.tolist())


def nll_value(value):
    """JSON-safe value plus explicit mathematical status; never omit its sample."""
    value=float(value)
    assert value>=0 and not math.isnan(value)
    return (value,'FINITE') if math.isfinite(value) else (None,'POSITIVE_INFINITY')


def evaluate(model,tokens,rows,out,protocol,H=None,R=None,theta0=None,execution_seconds=50.2,allow_test=False):
    """Same original scientific duration-batched CTC/greedy path; Set5 label map."""
    assert protocol==PROTOCOL and not H and not R, 'Set1 H/R are not Set5 summaries'
    assert (allow_test and all(r['split']=='test' for r in rows)) or all(r['split']=='dev' for r in rows)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    state=forward_state(model);training=model.training;model.eval()
    start=time.perf_counter();records=[];group_stats={};packs=duration_packs(rows)
    assert set(packs)==set(GROUPS)
    try:
        with torch.no_grad():
            for group,group_packs in packs.items():
                sums=[]
                for logical_id,pack in enumerate(group_packs):
                    total=0.
                    for chunk in execution_chunks(pack,execution_seconds):
                        batch=collate(chunk,tokens,'cuda:0','research')
                        losses,enc,el,info=evaluation_forward(model,batch);total+=float(losses.sum())
                        hypotheses=greedy(model,enc,el,tokens)
                        for j,(row,hyp) in enumerate(zip(chunk,hypotheses)):
                            ref=row.get('research_text_lid',row['training_text'])
                            value,status=nll_value(losses[j])
                            rec=dict(duration=row['duration'],target_length=info['target_lengths'][j],
                                encoder_length=info['encoder_lengths'][j],ctc_loss=value,ctc_status=status,
                                ctc_alignable=info['ctc_alignable'][j],alignment_slack=info['alignment_slack'][j],
                                logical_batch=logical_id,reference_id=None,split=row['split'])
                            rec.update(score_record(row['utt_id'],group,ref,hyp,protocol,row.get('speaker_id')))
                            records.append(rec)
                        del batch,losses,enc,el
                    sums.append(total)
                value,status=nll_value(np.mean(sums))
                group_stats[group]=dict(A=value,ctc_status=status,
                    batch_sums=[nll_value(v)[0] for v in sums],batch_ctc_status=[nll_value(v)[1] for v in sums],
                    logical_batches=len(group_packs),utterances=sum(len(p) for p in group_packs))
                write_json(out/'progress.json',dict(completed_group=group,utterances=len(records),total_utterances=len(rows),seconds=time.perf_counter()-start))
                print(json.dumps(dict(evaluation=str(out),completed_group=group,utterances=len(records))),flush=True)
        torch.cuda.synchronize()
        assert len(records)==len(rows) and {r['utt_id'] for r in records}=={r['utt_id'] for r in rows}
        invalid=[r['utt_id'] for r in records if not r['ctc_alignable']]
        pooled,status=nll_value(sum(r['ctc_loss'] if r['ctc_loss'] is not None else float('inf') for r in records)/len(records))
        metrics=dict(status='COMPLETE',protocol=protocol,research_protocol=VERSION,decoder='greedy',
            groups_ctc=group_stats,pooled_ctc=pooled,pooled_ctc_status=status,
            unalignable_ctc_utterances=invalid,ctc_diagnostic_complete_finite=not invalid,
            ctc_diagnostic_policy='stage07_set5_preserve_unalignable_evaluation_v1',
            audio_seconds=sum(r['duration'] for r in rows),seconds=time.perf_counter()-start,
            utterances=len(records),eval_no_grad=True,training_rng_restored=True,data_identity=control_identity(rows),
            logical_audio_seconds=50.2,execution_audio_seconds=execution_seconds,
            control_batch_ids={g:[[r['utt_id'] for r in p] for p in pp] for g,pp in packs.items()})
        metrics.update(summarize(records))
        with (out/'utterances.jsonl').open('w') as handle:
            for record in records:handle.write(json.dumps(record,ensure_ascii=False)+'\n')
        write_json(out/'metrics.json',metrics)
        return metrics
    finally:
        restore_forward_state(model,state);model.train(training)


def update(model,tokens,optimizer,allocation,stream,cfg,step,diagnostic=False,no_model_step=False):
    """One model step for six matched groups; original CTC-DRO/FAMO/CV algebra."""
    assert cfg['method'] in ['M0','M2','S5','CV-FAMO']
    famo=cfg['method'] in ['S5','CV-FAMO'];cross=cfg['method']=='CV-FAMO'
    model.train();optimizer.zero_grad(set_to_none=True);start=time.perf_counter()
    logical=stream.next_update(6);items=[]
    for group,rows in logical:
        assert len(execution_chunks(rows,cfg['execution_audio_seconds']))==1
        items.append(dict(group=group,rows=rows,batch=collate(rows,tokens,'cuda:0','research')))
    L=torch.zeros(6,device='cuda:0');before_b=torch.zeros_like(L)
    q=allocation.q.copy() if not famo else None
    z=allocation.xi.softmax(-1).detach() if famo else None
    phase=dict(acoustic_forward=0.,backward=0.,cv_noise=0.,cv_before=0.,optimizer=0.,
               after_feedback_forward=0.,cv_same_after_diagnostic=0.,task_feedback=0.)
    for item in items:
        j=GROUPS.index(item['group']);item['state']=forward_state(model)
        ts=time.perf_counter();loss,info=loss_one(model,item['batch']);phase['acoustic_forward']+=elapsed(ts)
        L[j]=loss.detach();item['info']=info
        ts=time.perf_counter()
        if famo:(z[j]*torch.log(loss+cfg['eps'])).backward()
        else:
            # Retain original multiplication/division order: CTCsum*(6q)/(4*6).
            ((loss*4.)*float(q[j]*6)/(cfg['loss_divisor']*6)).backward()
        del loss;phase['backward']+=elapsed(ts)
        if cross:
            official=forward_state(model);batch=item['batch'];ts=time.perf_counter()
            wave,snr=make_noise_view(batch[0],batch[1],item['rows'],experiment_seed=cfg['seed'],
                global_step=step,group_id=item['group'],snr_db=cfg['view_snr_db'])
            item['B']=(wave,*batch[1:]);item['snr']=snr;phase['cv_noise']+=elapsed(ts)
            ts=time.perf_counter()
            try:
                restore_forward_state(model,item['state'])
                with torch.no_grad():value,_=loss_one(model,item['B'])
                before_b[j]=value.detach();del value
            finally:restore_forward_state(model,official)
            phase['cv_before']+=elapsed(ts)
    if famo:
        raw=z/(L+cfg['eps']);a=raw/raw.sum();normalizer=raw.sum().detach()
        for parameter in model.parameters():
            if parameter.grad is not None:parameter.grad.div_(normalizer)
    else:a=torch.as_tensor(q,device='cuda:0',dtype=L.dtype)
    ts=time.perf_counter();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['grad_clip'],error_if_nonfinite=True)
    if not no_model_step:optimizer.step()
    phase['optimizer']+=elapsed(ts);official=forward_state(model)
    after=torch.zeros_like(L);same=torch.zeros_like(L);feedback={}
    if famo:
        ts=time.perf_counter()
        try:
            for item in items:
                restore_forward_state(model,item['state']);j=GROUPS.index(item['group'])
                with torch.no_grad():value,_=loss_one(model,item['B'] if cross else item['batch'])
                after[j]=value.detach();del value
                if no_model_step:torch.testing.assert_close(after[j],before_b[j] if cross else L[j],rtol=1e-5,atol=1e-6)
        finally:restore_forward_state(model,official)
        phase['after_feedback_forward']+=elapsed(ts)
        if cross and diagnostic:
            ts=time.perf_counter()
            try:
                for item in items:
                    restore_forward_state(model,item['state'])
                    with torch.no_grad():value,_=loss_one(model,item['batch'])
                    same[GROUPS.index(item['group'])]=value;del value
            finally:restore_forward_state(model,official)
            phase['cv_same_after_diagnostic']+=elapsed(ts)
        ts=time.perf_counter()
        if not no_model_step:feedback=allocation.feedback(((before_b if cross else L)+cfg['eps']).log(),(after+cfg['eps']).log(),1/(L+cfg['eps']))
        phase['task_feedback']+=elapsed(ts)
    elif cfg['method']=='M2' and not no_model_step:
        allocation.update((L*4.).tolist())
    from probal_signature import signature
    assert signature(rng_state())==signature(official['rng'])
    assert all(torch.equal(value,dict(model.named_buffers())[name]) for name,value in official['buffers'].items())
    micro=[dict(group_id=item['group'],utterance_ids=item['info']['utterance_ids'],
        audio_seconds=item['info']['audio_seconds'],padded_audio_seconds=item['info']['padded_audio_seconds'],
        ctc_sum=float(L[GROUPS.index(item['group'])]*4),alignment_min_slack=min(item['info']['alignment_slack'])) for item in items]
    audio=sum(item['audio_seconds'] for item in micro)
    result=dict(seconds=elapsed(start),logical_batches=6,execution_microbatches=6,microbatches=micro,
        batch_trace_sha256=trace_identity(logical),group_order=[g for g,_ in logical],L_before=L.tolist(),
        L_after=after.tolist() if famo and not cross else None,a=a.tolist(),
        z=z.tolist() if famo else None,xi=allocation.xi.detach().tolist() if famo else None,
        q_used=q.tolist() if not famo else None,q_after=allocation.q.tolist() if not famo else None,
        feedback=serial(feedback),gradient_norm=float(norm),clip_triggered=bool(norm>cfg['grad_clip']),
        phase_seconds=phase,audio_seconds=audio,examples=sum(len(item['utterance_ids']) for item in micro),
        extra_student_audio_seconds=audio*((1 if famo else 0)+(1 if cross else 0)+(1 if cross and diagnostic else 0)),
        train_rng_restored=True,model_buffers_restored=True,
        counts=dict(gradient_student_forwards=6,after_student_forwards=6 if famo else 0,
            cross_before_forwards=6 if cross else 0,diagnostic_same_after_forwards=6 if cross and diagnostic else 0))
    if cross:
        result.update(L_B_before=before_b.tolist(),L_B_after=after.tolist(),
            snr=[r for item in items for r in item['snr']],
            delta_cross=((before_b+cfg['eps']).log()-(after+cfg['eps']).log()).tolist())
        if diagnostic:
            ds=(L+cfg['eps']).log()-(same+cfg['eps']).log();dc=(before_b+cfg['eps']).log()-(after+cfg['eps']).log()
            result.update(L_A_after_diagnostic=same.tolist(),delta_same=ds.tolist(),feedback_sign_disagreement=(ds.sign()!=dc.sign()).tolist())
    return result
