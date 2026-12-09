"""Reapply initial and two saved two-update DiT heads to the same frozen visual conditions."""
from pathlib import Path
archive=Path('/data/s2/minseok/fp32-nov29/policies-b')
src=Path(__file__).with_name('dream_save.py')
exec(compile(src.read_text().split('obs=[];ys=[]')[0],str(src),'exec'))
torch.set_num_threads(4);be.enabled=False
pairs=[(8,24,'train'),(9,48,'train'),(11,32,'prior_validation')]+[(d,t,'new_holdout') for d in (12,20,31,37,44) for t in (24,48)]
records=[dict(demo=d,t=t,split=g,loss={}) for d,t,g in pairs];zs=[];ys=[]
with h5py.File(p) as f:
 for d,t,g in pairs:
  data=f[f'data/demo_{d}'];o=data['obs'];history.clear();step=0;conditions.clear()
  estimate(task,o['agentview_rgb'][t][::-1,::-1],o['eye_in_hand_rgb'][t][::-1,::-1],np.r_[o['ee_states'][t],o['gripper_states'][t]])
  zs.append(conditions[-1][:1].clone());a=data['actions'][t+1:t+4].copy();a[:,6]=(a[:,6]+1)/2;ys.append(torch.tensor(a[None],dtype=torch.float32))
handle.remove()
report=dict(model='DreamVLA',hdf5=p.name,scope='original DiT final projection. Before, CPU-trained and NPU-assisted trained heads on same CPU evaluator, same conditions and fixed per-input noise.',records=records)
for arm in ('base','cpu','tt'):
 head.load_state_dict(initial if arm=='base' else torch.load(archive/'generated'/f'dream_{arm}.pt',weights_only=True))
 for j in range(len(ys)):
  torch.manual_seed(33+j)
  with torch.no_grad():val=float(m.action_model.loss(ys[j],zs[j]))
  assert np.isfinite(val);records[j]['loss'][arm]=val
 (root/'results/dream-gain.json').write_text(json.dumps(report,indent=2));print(arm,[r['loss'][arm] for r in records],flush=True)
be.close()
