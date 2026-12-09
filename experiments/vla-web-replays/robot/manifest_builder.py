"""Index only completed sensor recordings, compare original and replay outcomes and decode all frames."""
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

work = Path(__file__).resolve().parent
original = Path('/workspace/workspace/outputs/vla7')
settings = [
    ('act-all.json', 'act', 'ACT', 'primary', 0, 'act_trained_seed0.json', 'act_capture.py',
     ['capture_video.py', 'launch_robot.sh'], 'act_trained_seed0.py', '동일한 공개 체크포인트에서 액션 헤드 SGD 2회 재학습', 'ALOHA Transfer Cube, top camera',25),
    ('diffusion-*.json', 'diffusion', 'Diffusion Policy', 'primary', 42, 'diffusion.json', 'diffusion_capture.py',
     ['capture_video.py','launch_robot.sh'], 'robot_trials.py', '동일한 공개 체크포인트에서 최종 1×1 합성곱 SGD 2회 재학습', 'PushT, simulator top-down RGB',10),
    ('flow.json', 'flow', 'FlowPolicy','primary',42,'flow.json','flow_roll_capture.py',
     ['hammer_camera.py','capture_video.py','launch_others.sh'],'flow_roll.py','전체 정책 2회 학습 후 보존된 각 체크포인트 로드', 'Adroit Hammer, top camera',25),
    ('flow-extended.json','flow-extended','FlowPolicy','extended-128',42,'flow_extended_rollout.json','flow_extended_roll_capture.py',
     ['hammer_camera.py','capture_video.py','launch_others.sh'],'flow_extended_roll.py','전체 정책 128회 학습 후 보존된 각 체크포인트 로드', 'Adroit Hammer, top camera',25),
    ('smol.json','smol','SmolVLA','primary',7,'smol_matched.json','smol_capture.py',
     ['smol_environment.py','smol_camera.py','capture_video.py','launch_others.sh'],'smol_matched.py','동일한 1,000스텝 체크포인트에서 액션 전문가 SGD 2회 재학습', 'LIBERO Spatial 0, init 0, agentview',20),
    ('act-device.json','act-device','ACT','device-1200',None,'act_device_trained_rollout.json','actdevice_capture.py',
     ['capture_video.py','launch_robot.sh'],'act_device_roll.py','액션 헤드 TTNN AdamW 1,200회 학습 후 보존된 체크포인트 로드', 'ALOHA Transfer Cube, top camera',25),
    ('smol-official-cpu.json','smol-official','SmolVLA','official-step1000',7,'smol_native_cpu.json','smol_official_capture.py',
     ['smol_environment.py','smol_camera.py','capture_video.py','launch_smol_official.sh'],'smol_native_roll.py','공식 실험적 TTNN 포트와 자체 processor · 로컬 LIBERO 1,000스텝 체크포인트 평가', 'LIBERO Spatial 0, init 0, agentview',20),
    ('smol-official-tt.json','smol-official','SmolVLA','official-step1000',7,'smol_native_tt.json','smol_official_capture.py',
     ['smol_environment.py','smol_camera.py','capture_video.py','launch_smol_official.sh'],'smol_native_roll.py','공식 실험적 TTNN 포트와 자체 processor · 로컬 LIBERO 1,000스텝 체크포인트 평가', 'LIBERO Spatial 0, init 0, agentview',20),
    ('smol-tail.json','smol-tail','SmolVLA','primary',7,'smol_matched.json','smol_tail_capture.py',
     ['smol_environment.py','smol_camera.py','capture_video.py','launch_smol_tail.sh'],'smol_matched.py','동일한 1,000스텝 체크포인트에서 액션 전문가 SGD 2회 재학습', 'LIBERO Spatial 0, init 0, agentview',20),
]

def digest(data):
    return hashlib.sha256(data).hexdigest()

def observation_hash(row):
    return row.get('initial_observation_sha256', row.get('initial_sha256'))

def verify(path):
    stats = json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=codec_name,width,height,nb_frames,duration','-of','json',str(path)]))['streams'][0]
    raw = subprocess.check_output(['ffmpeg','-nostdin','-v','error','-threads','1','-i',str(path),'-vf','scale=24:24,format=gray','-filter_threads','1','-threads','1','-f','rawvideo','-'])
    frames = np.frombuffer(raw,dtype='uint8').reshape(-1,24,24)
    assert len(frames)==int(stats['nb_frames']) and stats['codec_name']=='h264' and stats['width']>=192
    assert frames.std()>3 and (frames.max(0).astype('float32')-frames.min(0)).max()>4
    return {'width':stats['width'],'height':stats['height'],'frames':len(frames),'duration':float(stats['duration']),'bytes':path.stat().st_size,'sha256':digest(path.read_bytes())}

def build():
    entries = []
    weights = json.loads((work/'records/checkpoint_sha256.json').read_text())
    target = work/'manifest.json'
    old = {r['path']:r for r in json.loads(target.read_text())} if target.exists() else {}
    for glob,stem,model,scope,seed,reference,driver,helpers,base,protocol,camera,fps in settings:
        original_run = json.loads((original/reference).read_text())
        prior = original_run.get('rollouts',[dict(original_run,train='local')])
        for record in sorted((work/'records').glob(glob)):
            try:
                raw = json.loads(record.read_text())
                episode_results = raw.get('rollouts',[dict(raw,train='local')] if 'steps' in raw else [])
            except (json.JSONDecodeError, KeyError):
                continue
            for curr in episode_results:
                if stem=='smol-tail' and any(x['model']==model and x['scope']==scope and x['train']==curr['train'] and x['eval']==curr['eval'] for x in entries): continue
                train = curr['train']
                ev = curr['eval']
                init = curr.get('seed',seed)
                arm = f'{ev}-{init}' if seed is None else f'{train}-{ev}'
                path = work/'videos'/f'{stem}-{arm}.mp4'
                key = str(path)
                if key in old and 'policy_rng' in old[key] and old[key]['seed']==init and old[key]['bytes']==path.stat().st_size:
                    entries.append(old[key])
                    continue
                archived = next(r for r in prior if r['train']==train and r['eval']==ev and r.get('seed',seed)==init)
                compared = ('success','steps','max_reward','ever_achieved','policy_calls','calls')
                same = all(curr.get(k)==archived.get(k) for k in compared) and observation_hash(archived)==observation_hash(curr)
                proof = dict(model=model,train=train,eval=ev,scope=scope,seed=init,
                             success=curr['success'],steps=curr['steps'],initial_sha256=observation_hash(curr),
                             path=key,origin='replay',reference=reference,source=str(work/driver),
                             sources=[str(work/x) for x in helpers],original_source=base,record=str(record),
                             protocol=protocol,camera=camera,matched=same,expected_success=archived['success'],
                             expected_steps=archived['steps'],expected_initial_sha256=observation_hash(archived),fps=fps,
                             **verify(path))
                ids = {'act': ['act_pretrained'], 'act-device': ['act_pretrained','act_device_1200_head'], 'diffusion': ['diffusion_pretrained'], 'flow':[f'flow_2_{train}'], 'flow-extended':[f'flow_128_{train}'], 'smol':['smol_1000'],'smol-official':['smol_1000'],'smol-tail':['smol_1000']}[stem]
                proof['checkpoints']={i:weights[i]['sha256'] for i in ids}
                proof['logical_chip']={'act':15,'act-device':15,'smol':16,'smol-official':17,'smol-tail':15,'flow':17,'flow-extended':17}.get(stem,{'cpu-cpu':10,'cpu-tt':13,'tt-cpu':14,'tt-tt':11}.get(arm))
                if 'heldout_pred' in curr:
                    proof['heldout_action_maxabs_vs_original']=float(np.max(np.abs(np.asarray(curr['heldout_pred'])-np.asarray(archived['heldout_pred']))))
                proof['policy_rng'] = ('torch.manual_seed(31)' if stem in ('act','act-device','diffusion') else 'torch.manual_seed(88)' if stem.startswith('flow') else 'torch.manual_seed(42+i), np.random.seed(42+i)' if stem=='smol-official' else 'torch.Generator().manual_seed(42)')
                if 'max_reward' in curr:
                    proof['max_reward']=curr['max_reward']
                if stem=='diffusion':
                    proof['max_coverage_fraction_from_reward']=curr['max_reward']*0.95 if curr['max_reward']<1 else None
                    proof['success_coverage_threshold_exclusive']=0.95
                proof['data_device']='cpu'
                entries.append(proof)
    staging=target.with_suffix('.tmp')
    staging.write_text(json.dumps(entries,indent=2,ensure_ascii=False))
    staging.replace(target)
    print([(x['model'],x['scope'],x['train'],x['eval'],x['seed'],x['success'],x['steps'],x['matched']) for x in entries], flush=True)

if __name__=='__main__':
    build()
