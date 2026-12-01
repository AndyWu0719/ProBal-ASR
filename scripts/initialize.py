#!/usr/bin/env python
"""CPU seed initialization using the unchanged encoder-specific construction order."""
import argparse,sys,os,json,time
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.dont_write_bytecode=True;sys.path[:0]=[str(R/'src'),str(R/'scripts'),str(R/'scripts/frozen_source'),str(R/'third_party/espnet'),str(R)]
from probal_paths import activate,read_json,output_path
p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args();activate();cfg=read_json(a.config);os.environ['PROBAL_SET']=cfg['set'];os.environ['CUDA_VISIBLE_DEVICES']=''
import torch,probal_supplement as core
from probal_randomness import apply
core.validate_config(cfg);core.validate_data(cfg)
path=output_path(cfg['initial_state']);receipt=output_path(cfg['initial_manifest'])
if path.exists() or receipt.exists():raise FileExistsError('Initialization already exists; no overwrite')
# ESPnet's sampler modules call random.seed(42) at import time; the historical initializers had them
# imported before seed_all, so import the same modules first (Python RNG then equals a fresh seed).
import espnet2.tasks.asr  # noqa: F401
started=time.perf_counter();core.seed_all(cfg['seed']);model,tokens=core.construct_model(cfg,device='cpu',keep_pretrained_cache=True);apply(model,cfg.get('randomness',{}))
from probal_initialization import verify_encoder
ssl_identity=verify_encoder(model,cfg)
if hasattr(model.frontend,'pretrained_params'):del model.frontend.pretrained_params
custom=core.feedback.model_generators(model)
if custom:raise ValueError('Unexpected model-owned RNG requires explicit protocol extension')
module=core.data_module(cfg);stream=module.BalancedStream(module.read_rows(cfg['train_manifest'],['D_fit']),cfg['seed'],cfg['logical_audio_seconds']);model.train()
state=dict(version=core.VERSION,step=0,next_step=1,model=model.state_dict(),optimizer=None,allocation=None,sampler=stream.state_dict(),rng=core.set1.rng_state(),feedback_rng=core.feedback.capture_rng(custom),config=dict(seed=cfg['seed'],supplement_family=cfg['supplement_family']),data_sha256=cfg['data_sha256'],cuda_rng_policy='CPU_snapshot_then_manual_seed_all(seed)_before_first_formal_GPU_forward')
core.save_state(path,state);core.write_json(receipt,dict(**ssl_identity,status='FROZEN_CPU_INITIALIZATION',resolved_config=cfg,config_sha256=core.config_identity(cfg),seed=cfg['seed'],checkpoint=str(path),checkpoint_bytes=path.stat().st_size,checkpoint_sha256=core.sha256(path),sampler_signature=core.signature(state['sampler']),rng_signature=core.signature(state['rng']),trainable_parameters=sum(x.numel() for x in model.parameters() if x.requires_grad),tokens=len(tokens),gpu_seconds=0,wall_seconds=time.perf_counter()-started,source_files=core.source_files(cfg)))
print(receipt)
