"""Verify every matrix cell, video, input hash and portable evidence archive."""
import hashlib
import json
from pathlib import Path
import zipfile

import imageio.v2 as imageio
import numpy as np
from upper_rollout import ROOT, UPPER, MID
from mapush_policy import UPSTREAM


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads((ROOT/path).read_text())


def main():
    episodes=[]
    for weights in ['released','updated_cpu','updated_tt']:
        for backend in ['cpu','tt']:
            for seed in [0,1]:
                wlabel='released' if weights=='released' else 'updated' if weights==f'updated_{backend}' else f'on_{weights}'
                key=f'eval_{backend}_{wlabel}_{seed}'
                row=read(f'{key}.json')
                npz=np.load(ROOT/f'{key}.npz')
                media=ROOT/'media'/f'{key}.mp4'
                with imageio.get_reader(media) as reader:
                    n=reader.count_frames()
                    assert n==(row['steps']-1)//32+2
                    video_shape=reader.get_data(0).shape
                assert npz['obs'].shape[1]==26 and npz['action'].shape[1]==2 and bool(row['final_m']<1.)==row['success']
                episodes.append(dict(**{k:v for k,v in row.items() if k!='trace'},weights=weights,infer=backend,
                              raw=f'{key}.json',data=f'{key}.npz',video=f'media/{key}.mp4',
                              frame_count=n,video_sha256=digest(media),video_shape=video_shape))
    hashes={}
    for seed in [0,1]:
        all_hashes={row['start_sha256'] for row in episodes if row['seed']==seed}
        assert len(all_hashes)==1
        hashes[str(seed)]=all_hashes.pop()
    replay=read('replay.json')
    x=np.concatenate([np.load(ROOT/f'eval_cpu_released_{s}.npz')['obs'] for s in [0,1]])
    assert replay['obs_sha256']==hashlib.sha256(x.tobytes()).hexdigest()
    train={b:read(f'ppo_{b}.json') for b in ['cpu','tt']}
    assert train['cpu']['sample_sha256']==train['tt']['sample_sha256']
    weight_hashes={s:digest(p) for s,p in [('released',UPPER),('mid_released',MID)]+
                                [(f'updated_{b}',ROOT/f'updated_{b}.pt') for b in ['cpu','tt']]}
    sources=['upper_rollout.py','upper_checkpoint.py','upper_tt.py','upper_ppo.py','upper_replay.py','run.sh',
             'mapush_sim.py','mapush_policy.py','summarize_upper.py','UPPER_README.md']
    upstream_assets=['resources/robots/go1/xml/go1.xml','resources/objects/MiddleBox.urdf','resources/objects/obstacle.urdf',
                     'resources/actuator_nets/unitree_go1.pt','mqe/utils/locomotion_checkpoints/walk_these_ways/adaptation_module_latest.jit',
                     'mqe/utils/locomotion_checkpoints/walk_these_ways/body_latest.jit','mqe/envs/wrappers/utils/trajectory.py']
    report=dict(task='MAPush high-level long-horizon MuJoCo transfer',official_commit='0e61e1bac03ed42300b48bb988d4a5b87cdee13b',
                success_condition='horizontal physical box center to final goal < 1.0 m within 8000 x 0.02 s',
                sample_seeds=[11,12],evaluation_seeds=[0,1],initial_hashes=hashes,weight_sha256=weight_hashes,
                source_sha256={s:digest(ROOT/s) for s in sources},upstream_asset_sha256={s:digest(UPSTREAM/s) for s in upstream_assets},
                episodes=episodes,replay=replay,training=train)
    (ROOT/'upper_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    data=[*ROOT.glob('eval_*.json'),*ROOT.glob('eval_*.npz'),*ROOT.glob('collect_*.json'),*ROOT.glob('collect_*.npz'),
          *ROOT.glob('ppo_*.json'),*ROOT.glob('updated_*.pt'),*ROOT.glob('replay*.npz'),ROOT/'replay.json',ROOT/'upper_summary.json']
    for name,files in [('upper_port.zip',[ROOT/s for s in sources]),('upper_data.zip',data)]:
        with zipfile.ZipFile(ROOT/name,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for path in files:
                z.write(path,path.name)
    print('Verified',len(episodes),'episodes,',len(hashes),'initial state hashes, all twelve videos and data bundles.')


if __name__=='__main__': main()
