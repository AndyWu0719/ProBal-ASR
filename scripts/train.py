#!/usr/bin/env python
"""Configured fixed-update or cumulative-training-time execution."""
import argparse,json,os,sys,time,signal
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.dont_write_bytecode=True;sys.path[:0]=[str(R/'src'),str(R/'scripts'),str(R/'scripts/frozen_source'),str(R/'third_party/espnet'),str(R)]
from probal_paths import activate,read_json

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--stop',type=int);p.add_argument('--resume',action='store_true');p.add_argument('--paths');p.add_argument('--validate-only',action='store_true');args=p.parse_args()
 if args.paths:
  import yaml
  for k,v in yaml.safe_load(Path(args.paths).read_text()).items():
   if not k.startswith('PROBAL_'):raise ValueError('Unexpected path key')
   os.environ[k]=str(v)
 activate();cfg=read_json(args.config);os.environ['PROBAL_SET']=cfg['set']
 from probal_protocol import validate
 protocol=validate(cfg)
 if cfg.get('randomness') and protocol.get('randomness')!='explicit_overrides':raise ValueError('Randomness overrides require explicit_overrides protocol')
 if args.validate_only:
  print(json.dumps(dict(status='VALID_CONFIG',set=cfg['set'],encoder=cfg['encoder'],method=cfg['method'])));return
 import torch
 if cfg.get('training_budget_seconds') is not None:
  import probal_time_train as trainer
 else:
  import competitive_train as trainer
 if not torch.cuda.is_available():raise RuntimeError('CUDA device is required for acoustic training')
 if torch.cuda.device_count()!=1:raise RuntimeError('Bind exactly one device through CUDA_VISIBLE_DEVICES')
 for key,val in protocol['numerics'].items():
  if key=='cudnn_deterministic':torch.backends.cudnn.deterministic=val
  elif key=='cudnn_benchmark':torch.backends.cudnn.benchmark=val
  elif key=='matmul_tf32':torch.backends.cuda.matmul.allow_tf32=val
  elif key=='cudnn_tf32':torch.backends.cudnn.allow_tf32=val
 if protocol.get('device_allowlist') is not None and os.environ.get('CUDA_VISIBLE_DEVICES') not in protocol['device_allowlist']:raise ValueError('Device outside explicit protocol')
 for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,trainer.handle_signal)
 started=time.perf_counter()
 from probal_paths import output_path
 import importlib.metadata as md
 out=output_path(cfg['output_dir']);receipt_path=out/'attempts'/f'{time.time_ns()}_{os.getpid()}.json';receipt_path.parent.mkdir(parents=True,exist_ok=True)
 receipt=dict(status='RUNNING',config_path=str(Path(args.config).resolve()),gpu_name=torch.cuda.get_device_name(0),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),numerics=protocol['numerics'],cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),stop=args.stop)
 try:
  kwargs={'config_path':args.config} if cfg.get('training_budget_seconds') is not None else {}
  result=trainer.train(cfg,args.stop,args.resume,started,**kwargs);receipt.update(status=result['status'],step=result['step']);print(json.dumps(result,indent=2))
 except BaseException as error:
  receipt.update(status='FAILED',error=repr(error));raise
 finally:
  receipt['wall_seconds']=time.perf_counter()-started;receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')
if __name__=='__main__':main()
