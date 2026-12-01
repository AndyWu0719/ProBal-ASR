"""Raw encoder tensor identity checks from the historical initialization scripts."""
from pathlib import Path
import torch
from probal_paths import load_asr_yaml

def verify_encoder(model,cfg):
    params=load_asr_yaml(cfg['asr_config']);asset=Path(params['frontend_conf']['frontend_conf']['path_or_url'])
    if cfg['encoder']=='mms':raw=torch.load(str(asset/'pytorch_model.bin'),map_location='cpu',mmap=True)
    else:
        from safetensors.torch import load_file
        raw=load_file(str(asset/'model.safetensors'),device='cpu')
    matched=[]
    for name,value in model.frontend.upstream.upstream.model.state_dict().items():
        key=name if name in raw else 'wav2vec2.'+name
        if key not in raw:
            key=key.replace('.parametrizations.weight.original0','.weight_g').replace('.parametrizations.weight.original1','.weight_v')
        assert key in raw and torch.equal(value,raw[key]),'Raw SSL mismatch: '+name
        matched.append(name)
    return dict(raw_ssl_tensor_equality=True,raw_ssl_matched_tensors=len(matched))
