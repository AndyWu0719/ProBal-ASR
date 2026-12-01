"""Immutable observations at complete-update boundaries; never evaluate in training."""
import json,os,time
from pathlib import Path
import torch
import probal_competitive as core

def sources(cfg):
    result=core.source_files(cfg)
    here=Path(__file__).resolve().parent
    for name in ['probal_time_train.py','probal_time_grid.py']:
        p=here/name;result[str(p)]=core.sha256(p)
    return result

def save_observation(model,weights,stream,cfg,step,meta,identity,source_files,nominal_seconds,config_path):
    out=Path(cfg['output_dir']);target=out/'grid'/f't{nominal_seconds:06d}.pth'
    assert not target.exists(), 'Immutable grid point already exists; review continuity before resume'
    target.parent.mkdir(parents=True,exist_ok=True)
    tick=time.perf_counter()
    before_rng=core.signature(core.set1.rng_state());before_stream=core.signature(stream.state_dict())
    modes={n:m.training for n,m in model.named_modules()}
    payload=dict(version='time_to_target_model_only_v1',model={k:v.detach().cpu() for k,v in model.state_dict().items()},config=cfg,
                 config_sha256=core.config_identity(cfg),config_file_sha256=core.sha256(config_path),data_sha256=cfg['data_sha256'],
                 step=step,next_step=step+1,accepted_updates=step,run_id=cfg['run_id'],seed=cfg['seed'],nominal_seconds=nominal_seconds,
                 training_seconds=meta['training_seconds'],previous_training_seconds=meta.get('last_pre_update_training_seconds',0.),
                 last_update_seconds=meta.get('last_update_seconds',0.),initial_identity=identity,source_files=source_files,
                 sampler_signature=before_stream,rng_signature=before_rng,controller_updates=weights.updates)
    with target.open('xb') as handle:
        torch.save(payload,handle);handle.flush();os.fsync(handle.fileno())
    assert before_rng==core.signature(core.set1.rng_state()) and before_stream==core.signature(stream.state_dict())
    assert modes=={n:m.training for n,m in model.named_modules()}
    row=dict(run_id=cfg['run_id'],seed=cfg['seed'],method=cfg['display_name'],configuration_id=cfg['config_id'],step=step,
             nominal_seconds=nominal_seconds,training_seconds=meta['training_seconds'],checkpoint=str(target),
             checkpoint_sha256=core.sha256(target),config_sha256=core.sha256(config_path),source_id=f"{cfg['run_id']}:t{nominal_seconds:06d}",
             previous_training_seconds=payload['previous_training_seconds'],last_update_seconds=payload['last_update_seconds'],
             checkpoint_bytes=target.stat().st_size,rng_sampler_mode_unchanged=True,save_and_hash_seconds=time.perf_counter()-tick)
    with (out/'observations.jsonl').open('a') as handle:
        handle.write(json.dumps(row,allow_nan=False)+'\n');handle.flush();os.fsync(handle.fileno())
    meta['checkpoint_seconds']+=row['save_and_hash_seconds']
    return row
