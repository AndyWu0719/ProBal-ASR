#!/usr/bin/env python
"""Compose encoder/set/method/protocol without editing numerical kernels."""
import argparse,json,hashlib,os,sys
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.dont_write_bytecode=True;sys.path.insert(0,str(R/'src'))
from probal_paths import activate,read_json
from probal_sets import specification
HP_KEYS=('lr','weight_decay','grad_clip','lr_schedule','gamma','xi_lr','eta_q','alpha','cagrad_c')
p=argparse.ArgumentParser();p.add_argument('--encoder',choices=['mms','xlsr'],required=True);p.add_argument('--set',required=True);p.add_argument('--method',required=True);p.add_argument('--preset',choices=['default'],default='default');p.add_argument('--hparams',help='JSON file with the hyper-parameter values (see configs/toy/hparams_toy.json)');p.add_argument('--seed',type=int,default=0);p.add_argument('--protocol',required=True);p.add_argument('--output',required=True);p.add_argument('--time-budget',type=float);p.add_argument('--initial-state');p.add_argument('--initial-manifest');p.add_argument('--run-id',help='Unique directory name for an alternate run');p.add_argument('--settings',help='Optional method or budget settings, as JSON');a=p.parse_args()
activate();spec=specification(a.set);cfg=read_json(R/'configs/base.json');cfg.update(read_json(R/f'configs/methods/{a.preset}/{a.method}.json'))
hp=read_json(a.hparams) if a.hparams else {};cfg.update(hp.get('common',{}));cfg.update(hp.get(cfg['method'],{}))
cfg.update(encoder=a.encoder,set=a.set,seed=a.seed,supplement_family=f'{a.encoder}_{a.set}',kernel='set5' if a.set!='set1' else 'xlsr_set1' if a.encoder=='xlsr' else 'mms',protocol_file=str(Path(a.protocol).resolve()),protocol='gaptune_set1_v1_posttraining' if a.set=='set1' else 'gaptune_stage07_set5_v1' if a.set=='set5' else 'probal_generic_set',asr_config=str(R/f'configs/asr/{a.encoder}.yaml'),tokens_path=spec['tokens'],train_manifest=spec['manifests']['D_fit'],dev_manifest=spec['manifests']['dev'],dev_count=spec['split_counts']['dev'],train_count=spec['split_counts']['D_fit'],vocabulary_size=spec['vocabulary_size'])
for key in ['logical_audio_seconds','execution_audio_seconds','logical_batches_per_update']:cfg[key]=spec[key]
cfg['H']=[];cfg['R']=[]
if a.set=='set1':cfg['H']=['nan_commonvoice','cmn_fleurs','ron_fleurs'];cfg['R']=['ces_commonvoice','pol_M-AILABS','spa_voxforge']
cfg['feedback_namespace']='probel_stage10b/pi_after/v1' if a.encoder=='mms' and a.set=='set1' else 'probel_stage10/pi_after/v1' if a.set=='set1' else 'probal_taslp_supplement/set5_pi_after/v1' if a.set=='set5' else f'probal/{a.encoder}/{a.set}/pi_after/v1'
cfg['run_id']=f'{a.encoder}_{a.set}_{a.preset}_{a.method}_seed{a.seed}';cfg['output_dir']=str(Path(os.environ['PROBAL_OUTPUT_ROOT'])/cfg['run_id'])
cfg['canonical_method_id']=cfg['run_id'].rsplit('_seed',1)[0]
if a.run_id:
 if Path(a.run_id).name!=a.run_id or a.run_id in ('.','..'):raise ValueError('Invalid run id')
 cfg['run_id']=a.run_id
 cfg['output_dir']=str(Path(os.environ['PROBAL_OUTPUT_ROOT'])/a.run_id)
cfg['config_id']=cfg['run_id'];cfg['display_name']=a.method;cfg['dataset']=a.set;cfg['backbone']=a.encoder
entries=read_json(R/'configs/initial_states.json');found=next((x for x in entries if (x['encoder'],x['set'],x['seed'])==(a.encoder,a.set,a.seed)),None)
for key,override in [('initial_state',a.initial_state),('initial_manifest',a.initial_manifest)]:
 cfg[key]=override or (found[key] if found else str(Path(cfg['output_dir'])/('initial_state.pth' if key=='initial_state' else 'initialization.json')))
paths={'D_fit':cfg['train_manifest'],'dev':cfg['dev_manifest'],'tokens':cfg['tokens_path']}
if a.set!='set1':paths['group_map']=spec['group_map']
cfg['data_sha256']={k:hashlib.sha256(Path(v).read_bytes()).hexdigest() for k,v in paths.items()}
for k in ['trainable_parameters','base_trainable_parameters','source_config','source_output_dir']:cfg.pop(k,None)
if a.settings:
 settings=read_json(a.settings)
 allowed={'steps','start_step','parent_full_state','keep_state_steps','feedback_noise','static_q','shadow_every','shadow_k','schedule_variant','randomness_strength','devloss_interval','save_weights_steps','sampler','accum_batches','lr_warmup_updates','recipe'}
 if not set(settings)<=allowed:raise ValueError('Unknown settings: '+str(sorted(set(settings)-allowed)))
 cfg.update(settings)
 if 'randomness_strength' in settings:
  from probal_randomness import strength_overrides
  cfg['randomness']=strength_overrides(settings['randomness_strength'])
if a.time_budget:cfg.update(training_budget_seconds=a.time_budget,max_steps=read_json(a.protocol)['max_steps'],time_grid_seconds=list(range(900,int(a.time_budget)+1,900)))
missing=[k for k in HP_KEYS if k in cfg and cfg[k] is None]+[f'mafa.{k}' for k,v in (cfg.get('mafa') or {}).items() if v is None]
if missing:raise SystemExit(f'Hyper-parameters not set: {missing}. Pass them with --hparams FILE (format: configs/toy/hparams_toy.json).')
from probal_protocol import validate
validate(cfg);out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
if out.exists():raise FileExistsError(out)
out.write_text(json.dumps(cfg,indent=2)+'\n');print(out)
