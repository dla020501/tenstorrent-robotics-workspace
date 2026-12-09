"""Check whether output clipping changes held-out MSE comparisons; compare the first four applied actions."""
from pathlib import Path
import json,numpy as np,torch
D=Path(__file__).resolve().parent
inputs=np.load(D/'generated/octo-extended-inputs.npz')
x,b,t=[torch.from_numpy(inputs[k])[60:] for k in ('features','baseline','target')]
w=torch.load(D/'generated/octo-extended-tt.pt',weights_only=True)
corrected=b+x@w['weight'].T+w['bias']
a,c=[np.array([r['arm'] for r in json.load(open(D/'results'/f'physics-octo-physics-{i}.json'))[1:5]]) for i in (0,1)]
result=dict(heldout_count=len(b),heldout_components=b.numel(),base_clipped_mse=float(torch.mean((b.clamp(-1,1)-t)**2)),trained_clipped_mse=float(torch.mean((corrected.clamp(-1,1)-t)**2)),base_clipped_components=int((b.abs()>1).count_nonzero()),trained_clipped_components=int((corrected.abs()>1).count_nonzero()),first_chunk=dict(initial_index=0,steps=4,base=a.tolist(),trained=c.tolist(),arm_mae=float(np.abs((c-a)[:,:6]).mean()),gripper_equal=bool((a[:,6]==c[:,6]).all())))
(D/'results/octo-action-change.json').write_text(json.dumps(result,indent=2));print(result['base_clipped_mse'],result['trained_clipped_mse'],result['base_clipped_components'],result['trained_clipped_components'],result['first_chunk']['arm_mae'],result['first_chunk']['gripper_equal'])
