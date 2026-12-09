"""Independent native PyTorch autograd/SGD reference for the 128 analytical updates."""
from pathlib import Path
import hashlib,json
import numpy as np,torch
r=Path(__file__).resolve().parent
torch.set_num_threads(1)
d=np.load(r/'generated/octo-extended-inputs.npz');x,base,target=[torch.from_numpy(d[k]) for k in ('features','baseline','target')]
n=60;gen=np.random.default_rng(291130);indices=np.concatenate([gen.permutation(n) for _ in range(13)]).reshape(-1,6)[:128]
head=torch.nn.Linear(256,24);torch.nn.init.zeros_(head.weight);torch.nn.init.zeros_(head.bias)
opt=torch.optim.SGD(head.parameters(),lr=.01)
for idx in indices:
 opt.zero_grad();loss=torch.nn.functional.mse_loss(base[idx]+head(x[idx]),target[idx]);loss.backward();opt.step()
est=base+head(x)
out=dict(native_train_mse=float((est[:n]-target[:n]).square().mean().detach()),native_holdout_mse=float((est[n:]-target[n:]).square().mean().detach()),order_sha256=hashlib.sha256(indices.astype('<i8').tobytes()).hexdigest(),devices={})
for mode in ('cpu','tt'):
 p=r/'generated'/f'octo-extended-{mode}.pt'
 if p.exists():
  ck=torch.load(p,weights_only=True)
  diffs=torch.cat([(val-ck[k]).detach().flatten() for k,val in head.state_dict().items()]);out['devices'][mode]={'max_abs_weight_difference':float(diffs.abs().max()),'mae':float(diffs.abs().mean())}
  if mode=='cpu':assert out['devices'][mode]['max_abs_weight_difference']<2e-7
(r/'results/octo-autograd.json').write_text(json.dumps(out,indent=2));print(out)
