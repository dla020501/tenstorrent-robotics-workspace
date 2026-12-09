"""Locate the first differences on the same CPU-trained checkpoint under two inference devices."""
import json
from pathlib import Path
import numpy as np
from score import clearance

root=Path(__file__).resolve().parent
seed=42102
folders=[root/'rollouts'/f'cpu--{device}'/str(seed) for device in ['cpu','tt-xla']]
record=[json.loads((d/'measurements.json').read_text()) for d in folders]
io=[np.load(d/'policy_io.npz') for d in folders]
height=[clearance(m) for m in record]
xy=[np.array([m['box_xy'] for m in rows]) for rows in record]
result={}
for x,y,label,atol in [(io[0]['actor_outputs'],io[1]['actor_outputs'],'upper_action',.01),
                         (io[0]['lower_outputs'],io[1]['lower_outputs'],'lower_action',.01),
                         (xy[0],xy[1],'payload_xy_m',.01), (height[0],height[1],'min_corner_m',.01)]:
    diff=np.abs(x-y).reshape(len(x),-1).max(1)
    idx=np.flatnonzero(diff>atol)
    result[label]=dict(first_step_abs_max=float(diff[0]),threshold=atol,first_step_above_threshold=None if not len(idx) else int(idx[0]+1),
                       first_time_above_threshold_s=None if not len(idx) else float((idx[0]+1)*.02),peak_diff=float(diff.max()))
def intervals(h):
    ids=np.flatnonzero((np.arange(len(h))>=250)&(h>=.02))
    sub=[a for a in np.split(ids,np.flatnonzero(np.diff(ids)>1)+1) if len(a)>=25]
    return [[round(float((a[0]+1)*.02),2),round(float((a[-1]+1)*.02),2)] for a in sub]
out=dict(training='cpu',seed=seed,first_actor_inputs_exact_equal=bool(np.array_equal(io[0]['actor_inputs'][0],io[1]['actor_inputs'][0])),
         checkpoint='frozen, identical CPU-trained weights',delta=result,lift_intervals_s={k:intervals(h) for k,h in zip(['cpu','tt-xla'],height)},
         inference='This locates when the closed-loop time series diverged. It does not isolate a particular kernel as the cause of recontact.')
(root/'divergence.json').write_text(json.dumps(out,indent=2))
