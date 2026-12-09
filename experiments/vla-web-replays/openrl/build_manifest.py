"""Verify replay records against source experiment, MP4 schema and camera/action hashes."""
import hashlib
import json
import os
import subprocess
from collections import defaultdict
from pathlib import Path
root=Path(__file__).resolve().parent
archive=Path('/workspace/workspace/outputs/vla7')
res=root/'outputs'
source=root/'src'

def load(path):
    return json.loads(path.read_text())

records=[]
for capture_path in sorted(res.glob('*.capture.json')):
    cap=load(capture_path)
    stem=cap['id']
    if stem.startswith('rl-'):
        _,ev,suffix=stem.split('-',2)
        model,tr=suffix.rsplit('-',1)
        name=f'rl_roll_{ev}.json'
        code='rl_roll.py'
        match=lambda data: next(r for r in data['rollouts'] if r['method']==model and r['train']==tr and r['eval']==ev)
        protocol='Offline replay actor-head update, original frozen OpenVLA backbone, independent LIBERO Spatial episode'
        chip=22 if ev=='tt' else None
    elif stem.startswith('edge-'):
        _,tr,ev=stem.split('-')
        model='EdgeVLA'
        name=f'edge_roll_{tr}_{ev}.json'
        code='edge_roll.py'
        protocol='Exploratory reconstructed Qwen2 projector and action decoder, independent LIBERO Object episode'
        chip={'edge-tt-tt':23,'edge-cpu-tt':26}.get(stem)
        match=lambda data:data
    elif stem=='openvla-hf' or stem=='openvla-native':
        model='OpenVLA';tr='pretrained'
        ev='cpu' if stem=='openvla-hf' else 'tt'
        name='openvla_stock_pretrained_cpu.json' if ev=='cpu' else 'official_openvla_hfmatched.json'
        code='openvla_pretrained_cpu.py' if ev=='cpu' else 'official_openvla_hfmatched.py'
        protocol='Released Spatial weights, matched preprocessing, HF CPU BF16' if ev=='cpu' else 'Released Spatial weights, matched preprocessing, patched full TTNN model'
        chip=21 if ev=='tt' else None
        match=lambda data:data
    elif stem.startswith('openvla-head-'):
        model='OpenVLA'
        _,_,tr,ev=stem.split('-')
        name={('cpu','cpu'):'openvla.json',('cpu','tt'):'openvla_retry_cpu_tt.json',('tt','cpu'):'openvla_tt_cpu.json',('tt','tt'):'openvla_tt_tt.json'}[tr,ev]
        code='openvla_heads.py'
        protocol='Primary supervised one-step update of 256 OpenVLA action-token rows, separate LIBERO Spatial environment'
        chip=27
        match=lambda data:next(r for r in data['rollouts'] if r['train']==tr and r['eval']==ev)
    else:raise RuntimeError(stem)
    prior=match(load(archive/name))
    result_path=(res/'openvla_lockstep.json') if stem.startswith('openvla-head-') else res/name
    if not result_path.exists():continue
    try:
        check=match(load(result_path))
        if 'success' not in check:continue
    except (StopIteration,json.JSONDecodeError):continue
    keys=('steps','success','initial_observation_sha256')
    assert all(check[k]==cap[k] for k in keys), (stem,check,cap)
    video=Path(cap['path'])
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,codec_name,width,height,pix_fmt,avg_frame_rate','-of','json',str(video)]))['streams'][0]
    assert int(probe['nb_read_frames'])==cap['steps']+1 and probe['codec_name']=='h264' and probe['width']==512 and probe['height']==256 and probe['pix_fmt']=='yuv420p'
    assert cap['video_sha256']==hashlib.sha256(video.read_bytes()).hexdigest()
    row=dict(**cap, model=model,train=tr,eval=ev,device_id=chip, protocol=protocol,reference=str(archive/name),
             tt_visible_devices=chip, linux_device_node=({21:'/dev/tenstorrent/29',22:'/dev/tenstorrent/30',23:'/dev/tenstorrent/31',26:'/dev/tenstorrent/18',27:'/dev/tenstorrent/19'}).get(chip),
             origin='fresh policy-in-the-loop recording', capture_code=str(source/'capture.py'),run_code=str(source/code),
             runner=str(root/'run.sh'),sim_code=str(source/'sim.py'),capture_record=str(capture_path),result=str(result_path),
             source_result_match=all(prior[k]==cap[k] for k in keys),reference_success=prior['success'],reference_steps=prior['steps'],
             video_bytes=video.stat().st_size)
    if stem.startswith('rl-'):
        row['weights_source']=str(Path('/data/s2/minseok/vla7/generated') / ('rl-'+model+'.pt'))
        row['training_evidence']=str(archive/'rl_train_replay.json')
        row['training_code']=str(Path('/data/s2/minseok/vla7/rl_save.py'))
        row['training_origin']='Archived updated head restored for this recording'
    elif stem.startswith('edge-'):
        row['weights_source']=str(Path('/data/s2/minseok/vla7/generated') / ('edge_'+tr+'.pt'))
        row['training_evidence']=str(archive/'edge_train_replay.json')
        row['training_code']=str(Path('/data/s2/minseok/vla7/edge_save.py'))
        row['training_origin']='Archived updated projector restored for this recording'
    elif stem.startswith('openvla-head-'):
        row['training_evidence']=str(res/'openvla_lockstep.json')
        row['training_code']=str(source/'openvla_heads.py')
        row['training_origin']='One supervised update independently rerun and matched to archived training metrics before recording'
    else:
        row['weights_source']=str(Path('/data/s2/minseok/vla7/downloads/openvla-7b-finetuned-libero-spatial'))
        row['training_origin']='Released Spatial checkpoint'
    records.append(row)
groups=defaultdict(list)
for r in records:groups[(r['actions_float32_sha256'],r['raw_frames_sha256'],r['video_sha256'])].append(r['id'])
for r in records:
    r['identical_actions_raw_frames_and_mp4']=groups[(r['actions_float32_sha256'],r['raw_frames_sha256'],r['video_sha256'])]
tmp=root/'manifest.tmp'
tmp.write_text(json.dumps(records,indent=2))
os.replace(tmp,root/'manifest.json')
print(len(records),[r['id'] for r in records])
