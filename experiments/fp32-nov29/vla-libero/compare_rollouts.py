"""Compare same-observation decisions in the first simulator query in explicitly FP32 arithmetic."""
from pathlib import Path
import hashlib
import json
import numpy as np

root=Path(__file__).resolve().parent
rows=json.loads((root/'manifest.json').read_text())
out=[]
for stem,chunk in [('pi0_torch',32),('oft_torch',8),('adapter_torch',8),('merge_tall',8)]:
    group={(r['train'],r['eval']):r for r in rows if r['entry']==stem+'.py'}
    pairs=[(('cpu','cpu'),('cpu','tt'),'fixed CPU-trained weights; change eval'),
           (('tt','cpu'),('tt','tt'),'fixed NPU-trained weights; change eval'),
           (('cpu','cpu'),('tt','cpu'),'fixed CPU eval; change training'),
           (('cpu','tt'),('tt','tt'),'fixed NPU eval; change training')]
    for a,b,description in pairs:
        if a not in group or b not in group:continue
        ra,rb=(group[k] for k in (a,b))
        assert ra['initial_observation_sha256']==rb['initial_observation_sha256']
        if 'action_trace' not in ra or 'action_trace' not in rb:continue
        u,v=(np.load(i['action_trace'],allow_pickle=False) for i in (ra,rb))
        for rec,x in [(ra,u),(rb,v)]:
            assert x.dtype==np.float32 and x.shape==(rec['steps'],7)
            assert hashlib.sha256(x.astype('<f4',copy=False).tobytes()).hexdigest()==rec['actions_sha256']
        n=min(len(u),len(v),chunk)
        d=np.abs(np.subtract(u[:n],v[:n],dtype=np.float32))
        overlap=min(len(u),len(v))
        path_delta=np.abs(np.subtract(u[:overlap],v[:overlap],dtype=np.float32))
        def first_exceed(threshold):
            idx=np.flatnonzero(path_delta[:,:6].max(axis=1)>np.float32(threshold))
            return int(idx[0])+1 if len(idx) else None
        gripper=np.flatnonzero(np.sign(u[:overlap,6])!=np.sign(v[:overlap,6]))
        out.append(dict(trajectory_scope='Time-aligned applied actions; after the first policy chunk the two arms may have different state and observation.',overlapping_physics_steps=overlap,
                        first_physics_step_six_axis_delta_gt_0p001=first_exceed(.001),first_physics_step_six_axis_delta_gt_0p01=first_exceed(.01),
                        first_gripper_sign_divergence=int(gripper[0])+1 if len(gripper) else None,model=ra['model'],comparison=description,left=a,right=b,initial_observation_sha256=ra['initial_observation_sha256'],
            fixed_observation_action_count=n,mae_six_axes=float(d[:,:6].mean(dtype=np.float32)),max_abs_six_axes=float(d[:,:6].max()),
            mae_all_seven=float(d.mean(dtype=np.float32)),left_success=ra['success'],right_success=rb['success'],
            complete_trajectories_bitwise_equal=ra['actions_sha256']==rb['actions_sha256']))
(root/'comparison.json').write_text(json.dumps(out,indent=2))
