"""Validate shared initial states, terminal states and media; archive a rerunnable setup and raw measurements."""
import collections
import hashlib
import json
from pathlib import Path
import re
import subprocess
import zipfile
import numpy as np
import torch
R=Path(__file__).resolve().parent
N=R/'native_upper'
def load(f):return json.loads((R/f).read_text())
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def trace_ok(file,r):
    with np.load(file) as z:
        assert int(z['frames_t'][-1])==r['steps'] and len(z['root'])==len(z['dof'])
        d=np.linalg.norm(z['root'][-1,2,:2]-z['origin'][:2]-z['final'][:2])
        assert abs(float(d)-r['final_m'])<1e-5 and bool(d<1)==r['success']
        return len(z['frames_t'])
def graph(f):
    s=(R/f).read_text()
    return {k: len(re.findall(k.replace('.',r'\.'),s)) for k in ['stablehlo.multiply','stablehlo.add','stablehlo.dot','stablehlo.reduce','stablehlo.custom_call','bf16','f16','f64']}
def archive(name,files):
    with zipfile.ZipFile(R/name,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for f in sorted(set(files)):z.write(f,str(f.relative_to(R)))
def build():
    t=load('train_xla_vector.json');cpu=load('train_cpu_vector.json');p=load('precision.json')
    assert 'native_dot_same_norm_cpu_vs_npu' in p['weights']['released']
    info=load('inference.json')
    assert not info['aten_fallback'] and not t['stats']['aten_cpu_fallback']
    accum={}
    checks={}
    for network in ('policy','critic'):
        host=torch.load(R/f'cpu_vector_{network}_epoch10.pt',weights_only=True)
        device=torch.load(R/f'xla_vector_{network}_epoch10.pt',weights_only=True)
        checks[network]=dict(cpu_vector_vs_xla_vector_l2={k:float(torch.linalg.vector_norm(host[k]-device[k])) for k in host},npu_vs_author_cpu_l2=t['epochs'][-1]['net'][network]['deviation_from_author_cpu'],cpu_vector_vs_author_cpu_l2=cpu['epochs'][-1]['net'][network]['deviation_from_author_cpu'],from_author_start=t['epochs'][-1]['net'][network]['delta_from_author_start'])
    videos=[]
    starts={}
    rows=[]
    for seed in [2026,4027]:
        for tr in ['cpu','xla']:
            for ev in ['cpu','xla']:
                tag=f'seed{seed}_{ev}_resident_{tr}_vector'
                slots=[]
                for i in range(4):
                    path=N/f'{tag}_{i}.json'
                    r=load(path);key=f'{seed}.{i}';h=r['start_sha256']
                    assert h==starts.setdefault(key,h)
                    data=N/r['data'];frames=trace_ok(data,r)
                    row=dict(seed=seed,slot=i,train=tr,evaluate=ev,**{k:r[k] for k in ['reason','start_sha256','start_m','closest_m','final_m','steps','success','goal_xy']},raw=path.name,trace=data.name)
                    video=N/'media'/(path.stem+'.mp4')
                    if video.exists():
                        stream=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height','-of','json',str(video)]))['streams'][0]
                        assert int(stream['nb_read_frames'])==frames
                        v=dict(path=str(video.relative_to(R)),bytes=video.stat().st_size,sha256=digest(video),frames=frames,seed=seed,slot=i,train=tr,evaluate=ev,success=r['success'],steps=r['steps'])
                        videos.append(v);row['video']=v['path']
                    rows.append(row)
                    if r['success']:slots.append(i)
                accum[f'{seed}_{tr}_{ev}']=dict(success=len(slots),total=4,success_slots=slots)
    assert len(videos)==2 and videos[0]['slot']==videos[1]['slot']
    assert sum(v['bytes'] for v in videos)<1048576
    result=dict(scope='Released MAPush upper-level actor and critic. Ten full-batch PPO and Adam steps using identical 256 native transitions; lower command and locomotion networks plus Isaac Gym CPU PhysX stay on CPU.',chip=13,hardware='Blackhole',device_type='PJRT TT',skill_commit='fb21b800c5b4aa6351efd9110b7bc3d4eaae74f3',source_commit='0e61e1bac03ed42300b48bb988d4a5b87cdee13b',
            input=dict(transitions=256,data_sha256=t['sample_sha256'],fixed_observations=p['fixed_inputs'],fixed_observations_sha256=p['fixed_inputs_sha256']),
            training=dict(adam_start=9990,adam_end=10000,epochs=10,all_epochs_all_finite=all(all(d['finite'].values()) for r in t['epochs'] for d in r['net'].values()),weights_gradients_moments_device='xla:0',checks=checks,graph=graph('vector_update.stablehlo.mlir'),aten_fallback=t['stats']['aten_cpu_fallback'],calls={k:t['stats']['counters'][k] for k in ['ExecuteComputation','UncachedCompile','CachedCompile']}),
            checkpoints_sha256={tag:digest(N/f'resident_{tag}_vector.pt') for tag in ['cpu','xla']},inference=dict(submitted=info['submitted_batches'],aten_fallback=info['aten_fallback'],graph=graph('inference.stablehlo.mlir')),precision=p,
            matrix=accum,initial_sha256=starts,episodes=rows,videos=videos,limits='Two four-scene cohorts, one frozen on-policy batch and ten optimizer steps. Physics and lower-level command/locomotion ran on CPU. Vector operations are checked by HLO, runtime, compiled SFPU defines and sampled low bits, without a claim of general IEEE conformance.')
    result['paired_trajectory_diagnostics']={}
    for train in ['cpu','xla']:
        for seed in [2026,4027]:
            diffs=[]
            for i in range(4):
                def path(ev):return N/f'seed{seed}_{ev}_resident_{train}_vector_{i}.npz'
                with np.load(path('cpu')) as x,np.load(path('xla')) as y:
                    assert np.array_equal(x['obs'][0],y['obs'][0])
                    d0=np.abs(x['action'][0].astype('float32')-y['action'][0].astype('float32'))
                    d25=np.abs(x['action'][1].astype('float32')-y['action'][1].astype('float32'))
                    observed=min(len(x['root']),len(y['root']))-1
                    pose=np.max(np.abs(x['root'][:observed,2,:2]-y['root'][:observed,2,:2]),axis=1)
                    hits=np.flatnonzero(pose>.01)
                    diffs.append(dict(slot=i,first_action_absmax=float(d0.max()),control_step25_action_absmax=float(d25.max()),first_sampled_cuboid_xy_difference_above_1cm_step=int(x['frames_t'][hits[0]]) if len(hits) else None))
            result['paired_trajectory_diagnostics'][f'{seed}_{train}']=diffs
    if (R/'repeat_cpu.json').exists():result['repeat_cpu_control']=load('repeat_cpu.json')
    (R/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    code=[*R.glob('*.py'),*R.glob('*.sh'),*N.glob('*.py'),N/'run38.sh',N/'mid_mean.jit',R/'README.md',*(R/'runtime').glob('*')]
    archive('upper_code.zip',code)
    data=[R/'results.json',R/'input.pt',R/'author_updates.pt',R/'kernels.json',R/'inference.json',R/'precision.json',*R.glob('repeat_cpu.json'),*R.glob('fixed_*.npz'),*R.glob('*_epoch*.pt'),*R.glob('*mlir'),*R.glob('*metrics.txt'),*R.glob('train_*vector.json'),*N.glob('*.pt'),*N.glob('*.npz'),*N.glob('*.json'),*N.glob('*server.log'),*(R/'logs').glob('*.log')]
    archive('upper_evidence.zip',data)
    print('verified',len(rows),accum,videos)
if __name__=='__main__':build()
