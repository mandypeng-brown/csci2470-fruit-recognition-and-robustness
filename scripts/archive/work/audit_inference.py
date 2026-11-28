import csv, os, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
sys.path.insert(0,str(Path('outputs').resolve()))
from run_stage1 import encode, load_split, CLASSES

root=Path.home()/'Documents/Brown/2470/finalproject/csci2470-fruit-recognition-and-robustness/data/processed/fruit_691'
rows, labels, checksum=load_split(root)
model=sys.argv[1]
args=SimpleNamespace(model=model, method='linear' if model=='dinov3' else 'both', dataset=root,batch_size=16)
torch.set_num_threads(4)
device='mps' if torch.backends.mps.is_available() else 'cpu'
z, f, rev=encode(args,rows,device)
state=torch.load(f'outputs/stage1/{model}_linear/head.pt',map_location='cpu',weights_only=True)
assert state['weight'].shape==(5,f.shape[1]) and state['bias'].shape==(5,)
with torch.no_grad():
 features=torch.nn.functional.normalize(torch.from_numpy(f),dim=1)
 logits=torch.nn.functional.linear(features,state['weight'],state['bias']).numpy()
np.savez(f'work/audit-{model}.npz', linear=logits, zero=z if z is not None else [], revision=rev, split_sha=checksum)
