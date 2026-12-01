#!/usr/bin/env python
"""Check the actual prefix and imports without loading an acoustic checkpoint."""
import argparse,sys,os,json,importlib,importlib.metadata as md,hashlib,shutil
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.dont_write_bytecode=True;sys.path[:0]=[str(R/'src'),str(R/'third_party/espnet'),str(R/'scripts'),str(R/'scripts/frozen_source'),str(R)]
from probal_paths import activate
activate()
p=argparse.ArgumentParser();p.add_argument('--allow-no-cuda',action='store_true');a=p.parse_args()
# Tested environment (env/h20): Python 3.11.6, s3prl 0.4.18. The earlier environment used Python 3.10 and s3prl 0.4.15.
expected={'torch':'2.1.2+cu121','torchaudio':'2.1.2+cu121','espnet':'202205','s3prl':'0.4.18','transformers':'4.44.0','numpy':'1.23.5','scipy':'1.10.1'}
checks=[]
for name,version in expected.items():
 try:actual=md.version(name);checks.append(dict(check='version/'+name,actual=actual,expected=version,pass_=actual==version))
 except md.PackageNotFoundError:checks.append(dict(check='version/'+name,pass_=False,error='missing'))
checks.append(dict(check='python',actual=sys.version.split()[0],expected='3.11.6',pass_=sys.version.split()[0]=='3.11.6'))
for name in ['espnet2.asr.frontend.s3prl','gaptune_pilot','probel_stage10_feedback','probal_competitive']:
 try:
  m=importlib.import_module(name);f=Path(m.__file__).resolve();checks.append(dict(check='import/'+name,path=str(f),pass_=f.is_relative_to(R)))
 except Exception as e:checks.append(dict(check='import/'+name,pass_=False,error=type(e).__name__+': '+str(e)))
try:
 import torch
 available=torch.cuda.is_available()
 checks.append(dict(check='cuda',available=available,toolkit=torch.version.cuda,cudnn=torch.backends.cudnn.version(),pass_=available or a.allow_no_cuda))
 checks.append(dict(check='cuda_sm90_binary',arch_flags=torch._C._cuda_getArchFlags(),pass_='sm_90' in torch._C._cuda_getArchFlags()))
except Exception as e:checks.append(dict(check='cuda',pass_=False,error=str(e)))
sctk=Path(os.environ.get('PROBAL_SCTK_ROOT',str(Path(sys.prefix)/'share/probal-sctk')))
checks.append(dict(check='sclite',path=str(sctk/'bin/sclite'),pass_=os.access(sctk/'bin/sclite',os.X_OK)))
checks.append(dict(check='short_tmp',path=os.environ['TMPDIR'],pass_=len(os.environ['TMPDIR'])<=80))
result=dict(status='PASS' if all(c['pass_'] for c in checks) else 'FAIL',checks=checks)
print(json.dumps(result,indent=2));sys.exit(0 if result['status']=='PASS' else 1)
