from pathlib import Path
import json,hashlib,statistics
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
import torch
D=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
curves={k:read(D/f'curve-{k}.json') for k in ('cpu','tt')}
assert curves['cpu']['schedule_sha256']==curves['tt']['schedule_sha256']
assert curves['cpu']['weights_before']==curves['tt']['weights_before']
assert set(i[0] for i in curves['tt']['data']['train']).isdisjoint(i[0] for i in curves['tt']['data']['holdout'])
states={k:torch.load(D/f'trained-{k}.pt',weights_only=True) for k in ('cpu','tt')}
delta=torch.cat([(states['cpu'][n]-states['tt'][n]).flatten() for n in states['cpu']])
rows={}
for p in D.glob('roll-*/rows.json'):
    for r in read(p):
        key=r['weights'],r['index'];assert key not in rows
        clip=Path(r['video']);assert hashlib.sha256(clip.read_bytes()).hexdigest()==r['sha256']
        rows[key]={k:v for k,v in r.items() if k not in ('seconds','action_trace','video')}
        rows[key]['clip']=clip.name
pairs=[]
for i in range(5):
    orig,tt=rows['initial',i],rows['tt',i]
    assert orig['initial_observation_sha256']==tt['initial_observation_sha256']
    pairs.append(dict(index=i,baseline=orig,post=tt))
curve=curves['tt']['curve']
before=np.array(curve['0']['holdout']['per_trajectory']);after=np.array(curve['256']['holdout']['per_trajectory'])
rng=np.random.default_rng(631);boot=(after-before)[rng.integers(0,len(after),(10000,len(after)))].mean(1)
summary=dict(study='VLA-Adapter Object-Pro released checkpoint, fixed original model except final 896-to-7 action projection, eight-action chunks. Fixed inference features from both RGB cameras, state and task text. No training augmentation; readout-only behavioral cloning. CPU common scorer for raw holdout and matched MuJoCo episodes.',task='LIBERO Object task 0',params=int(sum(v.numel() for v in states['tt'].values())),updates=256,train_trajectories=24,holdout_trajectories=12,windows_per_trajectory=3,lr=.0001,batch_windows=4,
    cpu_npu_max=float(delta.abs().max()),cpu_npu_mae=float(delta.abs().mean()),weights_changed=curves['tt']['updated_values'],holdout_improved_trajectories=int((after<before).sum()),holdout_delta_after_minus_before_ci95=np.quantile(boot,[.025,.975]).tolist(),curve=curves,device=read(D/'active-device.json'),rollouts=pairs)
(D/'summary.json').write_text(json.dumps(summary,indent=2))
with ZipFile(D/'replay.zip','w',compression=ZIP_DEFLATED,compresslevel=7) as z:
    for pattern in ['*.py','*.sh','curve-*.json','summary.json','*.mlir','physics-state4.json','active-device.json','features.pt','trained-*.pt','clips/*.json','clips/*.actions.npy']:
        for f in sorted(D.glob(pattern)):z.write(f,f.relative_to(D))
print(summary['cpu_npu_max'],summary['holdout_improved_trajectories'])
