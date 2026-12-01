"""Portable roots and process-local caches. No training imports or random draws."""
import json
import os
from pathlib import Path
import tempfile
import sys
sys.dont_write_bytecode = True

ROOT = Path(os.environ.get('PROBAL_ROOT', Path(__file__).resolve().parents[1])).resolve()

def roots():
    defaults = {'PROBAL_ROOT': ROOT, 'PROBAL_DATA_ROOT': ROOT / 'assets',
                'PROBAL_MODEL_ROOT': ROOT / 'assets/models',
                'PROBAL_OUTPUT_ROOT': ROOT / 'outputs',
                'PROBAL_CACHE_ROOT': Path(tempfile.gettempdir()) / 'probal-cache'}
    return {k: Path(os.environ.get(k, str(v))).resolve() for k, v in defaults.items()}

def expand(value):
    if isinstance(value, dict): return {k: expand(v) for k, v in value.items()}
    if isinstance(value, list): return [expand(v) for v in value]
    if isinstance(value, str):
        for key, path in roots().items(): value = value.replace('${' + key + '}', str(path))
        if '${PROBAL_' in value: raise ValueError('Unresolved PROBAL path variable')
    return value

def read_json(path): return expand(json.loads(Path(path).read_text()))

def output_path(path):
    p = Path(path).resolve()
    if not p.is_relative_to(roots()['PROBAL_OUTPUT_ROOT']):
        raise ValueError('Output must be inside PROBAL_OUTPUT_ROOT')
    return p

def activate():
    r = roots()
    for k, v in r.items(): os.environ[k] = str(v)
    os.environ.update(GAPTUNE_ROOT=str(r['PROBAL_DATA_ROOT']), GAPTUNE_STAGE=str(ROOT),
                      PROJECT_ROOT=str(ROOT), SHARED_ASSET_ROOT=str(ROOT))
    session = r['PROBAL_CACHE_ROOT'] / (os.environ.get('PROBAL_PROCESS_ID') or f'pid-{os.getpid()}')
    names = {'NUMBA_CACHE_DIR': 'numba', 'TRITON_CACHE_DIR': 'triton',
             'TORCH_EXTENSIONS_DIR': 'torch_extensions', 'TORCHINDUCTOR_CACHE_DIR': 'inductor',
             'HF_HOME': 'hf', 'TRANSFORMERS_CACHE': 'hf/hub', 'HF_HUB_CACHE': 'hf/hub', 'HF_DATASETS_CACHE': 'hf/datasets',
             'XDG_CACHE_HOME': 'xdg', 'MPLCONFIGDIR': 'matplotlib', 'TORCH_HOME': 'torch',
             'PIP_CACHE_DIR': 'pip', 'NLTK_DATA': 'nltk', 'CONDA_PKGS_DIRS': 'conda'}
    for key, suffix in names.items():
        # Explicit per-process overrides are respected; reject source-tree caches.
        p = Path(os.environ.get('PROBAL_OVERRIDE_' + key, session / suffix)).resolve()
        if p.is_relative_to(ROOT) and not p.is_relative_to(r['PROBAL_OUTPUT_ROOT']):
            raise ValueError(f'{key} would write into the source tree')
        p.mkdir(parents=True, exist_ok=True); os.environ[key] = str(p)
    if 'PROBAL_TMP_ROOT' in os.environ:
        tmp = Path(os.environ['PROBAL_TMP_ROOT'])
        if not tmp.is_dir(): raise ValueError('PROBAL_TMP_ROOT must exist')
        os.environ['TMPDIR'] = tempfile.mkdtemp(prefix='pb-', dir=tmp)
    elif not os.environ.get('PROBAL_TMP_READY'):
        os.environ['TMPDIR'] = tempfile.mkdtemp(prefix='pb-', dir='/tmp')
    if len(os.environ['TMPDIR']) > 80: raise ValueError('TMPDIR must be a short path (<=80 chars)')
    os.environ['PROBAL_TMP_READY'] = '1'
    for k,v in {'PYTHONNOUSERSITE':'1','PYTHONDONTWRITEBYTECODE':'1','WANDB_MODE':'disabled',
                'TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2',
                'OPENBLAS_NUM_THREADS':'2','LC_ALL':'C.UTF-8','LANG':'C.UTF-8'}.items():os.environ[k]=v
    return r

def load_asr_yaml(path, overrides=None):
    import yaml
    cfg=expand(yaml.safe_load(Path(path).read_text()))
    def merge(dst, src):
        for key,val in src.items():
            if isinstance(val,dict) and isinstance(dst.get(key),dict):merge(dst[key],val)
            else:dst[key]=val
    if overrides:merge(cfg,overrides)
    if os.environ.get('PROBAL_SET') and 'non_linguistic_symbols' in cfg:
        cfg['non_linguistic_symbols'] = str(roots()['PROBAL_DATA_ROOT']/'manifests'/os.environ['PROBAL_SET']/'nlsyms.txt')
    if cfg.get("frontend_conf") and os.environ.get("TORCH_HOME"):
        cfg["frontend_conf"]["download_dir"] = os.environ["TORCH_HOME"]
    return cfg
