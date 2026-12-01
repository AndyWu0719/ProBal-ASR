"""State digest used to check that auxiliary forwards leave the random state untouched."""
import hashlib
import pickle

import numpy as np
import torch


def signature(value):
    """Deterministic state digest without hashing model/optimizer weight volumes."""
    h=hashlib.sha256()
    def put(x):
        if isinstance(x,torch.Tensor):
            h.update(str((x.dtype,tuple(x.shape))).encode());h.update(x.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(x,np.ndarray): h.update(str((x.dtype,x.shape)).encode());h.update(x.tobytes())
        elif isinstance(x,dict):
            for k in sorted(x,key=str): h.update(str(k).encode());put(x[k])
        elif isinstance(x,(list,tuple)):
            for v in x:put(v)
        else:h.update(pickle.dumps(x))
    put(value);return h.hexdigest()
