"""Validate the measured cohorts, per-parameter audit and the downloadable source/evidence packages."""
from collections import Counter
import re
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import zipfile
import numpy as np

root=Path(__file__).resolve().parent
native=root/'native_upper'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(p):return json.loads((root/p).read_text())
def cleaned(x):
    if isinstance(x,dict):return {k:cleaned(v) for k,v in x.items()}
    if isinstance(x,list):return [cleaned(v) for v in x]
    if isinstance(x,float) and not math.isfinite(x):return None
    return x

def check_video(path,expected):
    run=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries',
                        'stream=nb_read_frames,width,height','-of','json',str(path)],capture_output=True,text=True,check=True)
    stream=json.loads(run.stdout)['streams'][0]
    assert int(stream['nb_read_frames'])==expected and stream['width']==512 and stream['height']==360
    return dict(path=str(path.relative_to(root)),frame_count=expected,sha256=sha(path))

def main():
    p=argparse.ArgumentParser();p.add_argument('--final',action='store_true');args=p.parse_args()
    invalid=read('train_xla.json')
    (root/'baseline_failure.json').write_text(json.dumps(cleaned(invalid),allow_nan=False,indent=2)+'\n')
    records=[]
    hashes={}
    cases=[]
    for seed in (2026,4027):
        for weights in ['resident_cpu_primitive','resident_xla_primitive']:
            for backend in ['cpu','tt','xla']:
                cases.append((f'seed{seed}_{backend}_{weights}',weights,backend,seed))
    cases += [('eval_cpu_updated_cpu','author_cpu','cpu',2026),('seed2026_tt_updated_cpu','author_cpu','tt',2026),
              ('holdout_cpu_updated_cpu','author_cpu','cpu',4027),('seed4027_tt_updated_cpu','author_cpu','tt',4027),
              ('seed2026_cpu_old_hybrid','old_hybrid','cpu',2026),('seed2026_tt_old_hybrid','old_hybrid','tt',2026)]
    counts={}
    videos=[]
    for label,weights,infer,cohort in cases:
        files=[native/f'{label}_{i}.json' for i in range(4)]
        if not all(z.exists() for z in files):
            if args.final:raise FileNotFoundError([str(z) for z in files if not z.exists()])
            continue
        counts[label]=dict(succeeded=0,total=4,success_slots=[])
        for fn in files:
            r=json.loads(fn.read_text()); key=(cohort,r['slot'])
            assert r['start_sha256']==hashes.setdefault(key,r['start_sha256'])
            data=native/r['data']
            with np.load(data) as z:
                assert len(z['frames_t'])==len(z['root']) and int(z['frames_t'][-1])==r['steps']
                dist=float(np.linalg.norm(z['root'][-1,2,:2]-z['origin'][:2]-z['final'][:2]))
                assert abs(dist-r['final_m'])<1e-5 and bool(dist<1.)==r['success']
                video=native/'media'/(fn.stem+'.mp4')
                v=None
                if video.is_file() and video.stat().st_size>2000:
                    v=check_video(video,len(z['root']))
                    videos.append(v)
            if r['success']:
                counts[label]['succeeded']+=1
                counts[label]['success_slots'].append(r['slot'])
            records.append(dict(**{k:r[k] for k in ['seed','slot','steps','success','reason','start_m','closest_m','final_m','start_sha256','goal_xy','flags']},
                          weights=weights,inference=infer,raw=str(fn.relative_to(root)),data=str(data.relative_to(root)),data_sha256=sha(data),
                          video=v['path'] if v else None,physical_chip_inference=13 if infer=='xla' or (weights=='author_cpu' and infer=='tt' and cohort==4027) else 11 if infer=='tt' else None))
    source_origin=Path('/workspace/workspace/MAPush')
    model_paths={k:native/f'{k}.pt' for k in ['resident_cpu_primitive','resident_xla_primitive','old_hybrid']}
    model_paths['author_cpu']=native/'updated_cpu.pt'
    for k,rel in [('released_upper','resources/goals_net/example.pt'),('released_mid','resources/command_nets/1.2x1.2.pt')]:
        model_paths[k]=source_origin/rel
    training={k:read(f'train_{k}.json') for k in ('cpu','cpu_primitive','xla_primitive')}
    train=training['xla_primitive']
    assert not train['stats']['aten_cpu_fallback'] and train['stats']['counters']['ExecuteComputation']==10
    assert all(n['step']==9990+i and all(n['finite'].values()) and all(v=='xla:0' for v in n['devices'].values()) for i,e in enumerate(train['epochs'],1) for n in e['net'].values())
    assert read('xla_stages.json')['split']['primitive']['head']['mae']<.01
    if args.final:assert len(records)==72
    opcounts=dict(Counter(re.findall(r'stablehlo\.([a-z_]+)',(root/'primitive_update.stablehlo.mlir').read_text())))
    assert not {'custom_call','send','recv'}.intersection(opcounts)
    report=dict(provisional=not args.final,task='MAPush upper native CPU PhysX, 2026-11-27',cohort_unit='four distinct original vectorized initial scenes per seed',
                official_commit='0e61e1bac03ed42300b48bb988d4a5b87cdee13b',skill_commit=(root/'skill_revision.txt').read_text().strip(),
                counts=counts,initial_sha256={f'{k[0]}_{k[1]}':v for k,v in hashes.items()},episode_count=len(records),episodes=records,
                videos=videos,checkpoint_sha256={k:sha(f) for k,f in model_paths.items()},training=training,optimizer=read('optimizer_audit.json'),
                baseline_failure=cleaned(invalid),native_layer_norm_probe=read('xla_stages.json'),
                fixed_ttnn=read('parity_ttnn.json'),fixed_xla=read('parity_xla.json') if (root/'parity_xla.json').exists() else None,
                xla_eval=read('xla_inference.json') if (root/'xla_inference.json').exists() else None,
                hlo_op_counts=opcounts,train_chip=11,eval_ttnn_chip=11,extra_eval_chip=13,metrics='xla_primitive_metrics.txt',stablehlo='primitive_update.stablehlo.mlir')
    (root/'upper27_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    code=[*root.glob('*.py'),*root.glob('*.sh'),*native.glob('*.py'),native/'run38.sh',native/'mid_mean.jit',root/'REPORT.md',root/'skill_revision.txt',
          *[f for f in (root/'runtime').glob('*') if f.name!='base_task_original.py']]
    with zipfile.ZipFile(root/'upper27_code.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in code:z.write(f,str(f.relative_to(root)))
    evidence=[root/'upper27_summary.json',root/'input.pt',root/'author_updates.pt',root/'baseline_failure.json',root/'old_hybrid.json',root/'fixed_inputs.json',
              *root.glob('*_epoch*.pt'),*root.glob('*.mlir'),*root.glob('*metrics.txt'),root/'optimizer_audit.json',root/'xla_stages.json',
              *root.glob('parity_*.json'),*root.glob('train_*primitive.json'),root/'train_cpu.json',*root.glob('xla_inference.json'),*native.glob('*.pt'),
              *native.glob('*.npz'),*native.glob('*.json'),*native.glob('*server.log'),*(root/'logs').glob('*.log')]
    with zipfile.ZipFile(root/'upper27_data.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(set(evidence)):z.write(f,str(f.relative_to(root)))
        for k in ['released_upper','released_mid']:z.write(model_paths[k],str(model_paths[k].relative_to(source_origin)))
    print('verified',len(records),'episodes and',len(videos),'videos. counts:',counts,flush=True)
if __name__=='__main__':main()
