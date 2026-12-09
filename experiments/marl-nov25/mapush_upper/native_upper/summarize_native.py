"""Verify the native four-way data, repeated trajectories, video hashes, and fixed-input error."""
from pathlib import Path
import hashlib
import json
import sys
import zipfile
import imageio.v2 as imageio
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from upper_rollout import UPPER, MID, load_checkpoint


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def read(name):return json.loads((ROOT/name).read_text())


def main():
    rows=[]
    repeats=[]
    for weights in ['released','updated_cpu','updated_tt']:
        for infer in ['cpu','tt']:
            for i in range(4):
                key=f'eval_{infer}_{weights}_{i}'
                r=read(key+'.json')
                z=np.load(ROOT/r['data'])
                assert int(z['frames_t'][-1])==r['steps']
                assert bool(r['final_m']<1.)==r['success']
                measured=float(np.linalg.norm(z['root'][-1,2,:2]-z['origin'][:2]-z['final'][:2]))
                assert abs(measured-r['final_m'])<1.e-5
                vid=ROOT/'media'/(key+'.mp4')
                with imageio.get_reader(vid) as rd:
                    frames=rd.count_frames()
                    assert frames==len(z['root'])
                    assert rd.get_data(0).shape==(360,512,3)
                rows.append(dict(**r,weights=weights,infer=infer,raw=key+'.json',video=f'media/{key}.mp4',
                                 frames=frames,video_sha256=digest(vid),npz_sha256=digest(ROOT/r['data'])))
                if weights=='released':
                    c=read(f'repeat_{infer}_released_{i}.json')
                    rz=np.load(ROOT/c['data'])
                    fields=['obs','action','root','dof','reward','frames_t','waypoint','final','origin','next_obs']
                    exact={k:bool(np.array_equal(z[k],rz[k])) for k in fields}
                    repeats.append(dict(slot=i,backend=infer,successes=[r['success'],c['success']],
                                        steps=[r['steps'],c['steps']],same_initial_hash=c['start_sha256']==r['start_sha256'],
                                        same_sampled_arrays=exact))
    slot_hashes={}
    for i in range(4):
        starts={r['start_sha256'] for r in rows if r['slot']==i}
        assert len(starts)==1
        slot_hashes[str(i)]=starts.pop()
    divergences=[]
    for i in range(4):
        a=np.load(ROOT/f'eval_cpu_released_{i}.npz')
        b=np.load(ROOT/f'eval_tt_released_{i}.npz')
        assert np.array_equal(a['obs'][0],b['obs'][0])
        horizon=min(len(a['root']),len(b['root']))-1
        dist=np.linalg.norm(a['root'][:horizon,2,:2]-b['root'][:horizon,2,:2],axis=1)
        divergences.append(dict(slot=i,first_action_max_abs=float(abs(a['action'][0]-b['action'][0]).max()),
                    box_separation_m={str(t):float(dist[t//32]) for t in [32,320,992,1984,3200,6400] if t//32<horizon},
                    maximum_over_common_recorded_times_m=float(dist.max())))
    train={b:read('ppo_'+b+'.json') for b in ['cpu','tt']}
    assert train['cpu']['sample_sha256']==train['tt']['sample_sha256']
    ck=[torch.load(ROOT/('updated_'+b+'.pt'),weights_only=True) for b in ['cpu','tt']]
    trained_differences={}
    m=load_checkpoint(UPPER)
    for k in ['policy','critic']:
        names=[j for j,p in m.models[k].named_parameters() if p.requires_grad]
        diff=torch.cat([(ck[0][k][j]-ck[1][k][j]).ravel() for j in names])
        trained_differences[k]=dict(mae=diff.abs().mean().item(),max_abs=diff.abs().max().item(),l2=diff.norm().item())
    replay=read('replay.json')
    fixed=np.concatenate([np.load(ROOT/f'eval_cpu_released_{i}.npz')['obs'] for i in range(4)])
    assert hashlib.sha256(fixed.tobytes()).hexdigest()==replay['sha256']
    sources=[ROOT/'NATIVE_README.md',ROOT/'mid_mean.jit',*(ROOT.glob('*.py')),ROOT/'run38.sh']
    root_src=[ROOT.parent/s for s in ['upper_checkpoint.py','upper_tt.py','upper_rollout.py','upper_ppo.py','upper_replay.py',
                                      'run.sh','mapush_policy.py','mapush_sim.py']]
    data=[*(ROOT.glob('*.npz')),*(ROOT.glob('*.json')),*(ROOT.glob('updated_*.pt'))]
    report=dict(task='MAPush original high-level wrapper and native Isaac Gym Preview 4 CPU PhysX runtime',
                official_commit='0e61e1bac03ed42300b48bb988d4a5b87cdee13b',
                eval_seed=2026,slots=4,train_seed=110,truncated_training_segments=2,segment_steps=128,
                duration_per_action_s=.02,time_limit_observed_control_calls=8002,source_sha256={p.name:digest(p) for p in sources},
                weights_sha256={'released':digest(UPPER),'mid':digest(MID),**{f'updated_{b}':digest(ROOT/f'updated_{b}.pt') for b in ['cpu','tt']}},
                initial_hashes=slot_hashes,episodes=rows,release_repeat=repeats,same_weight_release_divergence=divergences,
                training=train,trained_parameter_differences=trained_differences,replay=replay,
                stage_precision=read('precision_stages.json'),
                counts={f'{w}_{b}':sum(r['success'] for r in rows if r['weights']==w and r['infer']==b) for w in ['released','updated_cpu','updated_tt'] for b in ['cpu','tt']})
    dst=ROOT/'native_upper_summary.json'
    dst.write_text(json.dumps(report,indent=2)+'\n')
    share=[ROOT.parent.parent/'mapush/native_runtime.sh',Path('/data/s2/minseok/vla7/human_isaac_env.sh')]
    with zipfile.ZipFile(ROOT/'native_upper_port.zip','w',compression=zipfile.ZIP_DEFLATED) as archive:
        for p in sources:archive.write(p,'native_upper/'+p.name)
        for p in root_src:archive.write(p,p.name)
        for p in share:
            if p.exists():archive.write(p,'shared_runtime/'+p.name)
    with zipfile.ZipFile(ROOT/'native_upper_data.zip','w',compression=zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(set(data+[dst,ROOT/'unchanged_cli.log',ROOT/'export.log',ROOT/'upper_native_smoke.log',ROOT/'eval_cpu_released_server.log'])):archive.write(p,p.name)
    print('Validated 24 native physical episodes and videos, four paired scenes and eight repeat episodes.')
    print(report['counts'])
    print('all saved repeated arrays identical',all(all(row['same_sampled_arrays'].values()) for row in repeats))


if __name__=='__main__':main()
