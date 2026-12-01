"""Small Stage-01 runtime on the author's ESPnet architecture, without editable imports."""
import argparse,contextlib,datetime,hashlib,itertools,json,os,random,re,subprocess
from pathlib import Path
from probal_paths import roots, load_asr_yaml
import numpy as np
import soundfile as sf
import torch
import torchaudio
import yaml
ROOT=Path(os.environ['GAPTUNE_ROOT']); STAGE=Path(os.environ['GAPTUNE_STAGE'])

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def seed_all(seed):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
def provenance(args,manifest=None,checkpoint=None):
 import espnet2.tasks.asr, s3prl, transformers
 return dict(evidence_level='ENGINEERING_VALIDATION',start_utc=now(),config=vars(args),code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),code_dirty=subprocess.check_output(['git','status','--porcelain'],text=True),data_manifest=str(manifest) if manifest else None,manifest_sha256=hashlib.sha256(Path(manifest).read_bytes()).hexdigest() if manifest else None,starting_checkpoint=str(checkpoint) if checkpoint else None,seed=args.seed,gpu={'physical_index':os.environ.get('GAPTUNE_GPU_INDEX'),'uuid':os.environ.get('GAPTUNE_GPU_UUID'),'logical_index':0 if torch.cuda.is_available() else None,'name':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},modules={m.__name__:m.__file__ for m in [espnet2.tasks.asr,s3prl,transformers]})
def read_manifest(path):
 rows=[json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
 assert rows and len({r['utt_id'] for r in rows})==len(rows)
 return rows

def build(name,device='cpu',new_vocab=None):
 from espnet2.tasks.asr import ASRTask
 cfg=load_asr_yaml(STAGE/'configs/asr/xlsr.yaml')
 if new_vocab is not None:cfg['token_list']=Path(new_vocab).read_text().splitlines()
 model=ASRTask.build_model(argparse.Namespace(**cfg))
 # ASRTask initialize() reloads the frontend's pretrained weights, as in the author recipe.
 checkpoint=ROOT/'models/released'/name/'valid.loss.best.pth'
 if new_vocab is None:
  state=torch.load(checkpoint,map_location='cpu');result=model.load_state_dict(state,strict=True)
  assert not result.missing_keys and not result.unexpected_keys
  del state
 # Duplicate CPU pretrained cache is not needed after initialization, and is not a parameter.
 if hasattr(model.frontend,'pretrained_params'):del model.frontend.pretrained_params
 return model.to(device),cfg,checkpoint if new_vocab is None else ROOT/'models/pretrained/wav2vec2_xls_r_300m'

def audio_path(row):return roots()['PROBAL_DATA_ROOT'] / (row.get('audio_path') or row.get('relative_audio_path') or row.get('path'))
def load_audio(row):
 w,sr=sf.read(audio_path(row),dtype='float32',always_2d=True);w=torch.from_numpy(w.mean(axis=1))
 if sr!=16000:w=torchaudio.functional.resample(w,sr,16000)
 assert w.numel()>0 and torch.isfinite(w).all()
 return w

def target_ids(row,tokens,protocol='original'):
 from espnet2.text.char_tokenizer import CharTokenizer
 tok=CharTokenizer(non_linguistic_symbols={x for x in tokens if x.startswith('[') and x.endswith(']')},remove_non_linguistic_symbols=False)
 if protocol=='original':
  text=row.get('recipe_text_lid') or row.get('normalized_text')
  if text is None:
   raw=row.get('text') or row.get('transcript') or row['raw_text'];text=f"[{row['language']}] "+raw
 else:
  text=row.get('research_text_lid') or row.get('training_text')
 assert text is not None
 if not text.startswith('['):text=f"[{row['language']}] "+text
 ts=tok.text2tokens(text);mapping={t:i for i,t in enumerate(tokens)}
 ids=[mapping.get(t,mapping['<unk>']) for t in ts]
 assert ids and 0 not in ids
 return ids,ts.count('<unk>')+sum(t not in mapping for t in ts),text

def collate(rows,tokens,device,protocol='original'):
 waves=[load_audio(r) for r in rows];targets=[target_ids(r,tokens,protocol) for r in rows]
 speech=torch.nn.utils.rnn.pad_sequence(waves,batch_first=True).to(device)
 lens=torch.tensor([w.numel() for w in waves],device=device,dtype=torch.long)
 text=torch.nn.utils.rnn.pad_sequence([torch.tensor(t[0],dtype=torch.long) for t in targets],batch_first=True,padding_value=-1).to(device)
 tl=torch.tensor([len(t[0]) for t in targets],device=device,dtype=torch.long)
 return speech,lens,text,tl,{'utterance_ids':[r['utt_id'] for r in rows],'audio_seconds':sum(w.numel() for w in waves)/16000,'padded_audio_seconds':speech.numel()/16000,'unknown_characters':sum(t[1] for t in targets),'transcripts':[t[2] for t in targets]}

def checked_forward(model,batch,valid=False):
 speech,lens,text,tl,info=batch
 encoded,el=model.encode(speech,lens)
 if isinstance(encoded,tuple):encoded=encoded[0]
 assert el.ndim==1 and (el>0).all() and (el<=encoded.shape[1]).all()
 # Author/S3PRL convention: ceil(samples/320), followed by conv2d2 (k3/s2 then k3/s1).
 fl=(lens-1)//320+1;expected=(fl-1)//2-2
 assert torch.equal(el,expected),f'Encoder length mismatch {el} vs {expected}'
 repeats=torch.stack([(text[i,1:int(tl[i])]==text[i,:int(tl[i])-1]).sum() for i in range(len(tl))])
 need=tl+repeats
 if not bool((el>=need).all()):raise ValueError(f'Unalignable CTC: actual frames={el.tolist()} target+repeat={need.tolist()} ids={info["utterance_ids"]}')
 loss=model.ctc(encoded,el,text,tl,utt_id=info['utterance_ids'],valid=valid)
 assert bool(torch.isfinite(loss).all()),'Non-finite CTC loss (zero_infinity=False)'
 return loss,encoded,el,dict(info,encoder_lengths=el.tolist(),target_lengths=tl.tolist(),adjacent_repeats=repeats.tolist(),alignment_slack=(el-need).tolist())

def decode(model,batch,tokens):
 model.eval()
 with torch.no_grad():
  _,enc,lens,info=checked_forward(model,batch,valid=True);ids=model.ctc.argmax(enc)
 out=[]
 for r,n in zip(ids,lens):
  collapsed=[k for k,_ in itertools.groupby(r[:int(n)].tolist()) if k!=0]
  s=''.join(tokens[k] for k in collapsed).replace('<space>',' ').replace('<sos/eos>','')
  out.append(s)
 return out,info

def init_dro(model,rows,out):
 groups=sorted({r['group_id'] for r in rows});out=Path(out);out.mkdir(parents=True,exist_ok=True)
 (out/'category2numbatches').write_text(''.join(f'{g} 1\n' for g in groups))
 (out/'utt2category').write_text(''.join(f'{r["utt_id"]} {r["group_id"]}\n' for r in rows))
 if hasattr(model.ctc.ctc_loss,'init_weights'):model.ctc.ctc_loss.init_weights(out,out)
 return groups

def qstate(model):
 c=model.ctc.ctc_loss
 return c.training_state_dict() if hasattr(c,'training_state_dict') else None

def safe_same(a,b):
 if isinstance(a,torch.Tensor):return torch.equal(a,b)
 if isinstance(a,dict):return a.keys()==b.keys() and all(safe_same(a[k],b[k]) for k in a)
 if isinstance(a,list):return len(a)==len(b) and all(safe_same(x,y) for x,y in zip(a,b))
 return a==b
