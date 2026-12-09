"""Extract immutable pretrained Octo features once on CPU. Training and holdout are disjoint whole demonstrations."""
from pathlib import Path
import os,sys
src=Path(__file__).with_name('residual_gain.py')
exec(compile(src.read_text().split('job=sys.argv[2]')[0],str(src),'exec'))
fractions=[.08,.20,.35,.5,.68,.84]
features=[];base=[];targets=[];index=[];p.backend='cpu';be.enabled=False
with h5py.File(fpath) as f:
 for split,demos in [('train',list(range(10))),('holdout',[12,14,20,25,31,34,37,40,44,46])]:
  for demo in demos:
   d=f[f'data/demo_{demo}'];last=len(d['actions'])-horizon-2
   for frac in fractions:
    t=int(last*frac);ob,y=load_demo(f,demo,t)
    client._episode=1;client._step=0
    a=frozen_action(*ob);features.append(feature()[0].clone());base.append(torch.from_numpy(a[:,:6].copy()).flatten());targets.append(y.flatten())
    index.append(dict(split=split,demo=demo,t=t))
   print(split,demo,len(features),flush=True)
np.savez_compressed(root/'generated/octo-extended-inputs.npz',features=torch.stack(features).numpy(),baseline=torch.stack(base).numpy(),target=torch.stack(targets).numpy())
(root/'results/octo-extended-inputs.json').write_text(json.dumps(dict(task=task,hdf5=fpath.name,index=index,timestep_fractions=fractions,dataset_sha256=hashlib.sha256((root/'generated/octo-extended-inputs.npz').read_bytes()).hexdigest())))
srv.terminate();srv.wait();be.close()
