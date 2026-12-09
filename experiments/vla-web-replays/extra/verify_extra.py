"""Decode recorded supplementary episodes and compare them to the archived run."""
import hashlib
import json
import subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
orig=Path('/workspace/workspace/outputs/tt_research_readiness')
sim=Path('/workspace/vla-jepa-base-p150/demo/harness')
def rows(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def probe(p):
    s=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=codec_name,pix_fmt,nb_read_frames,width,height','-of','json',str(p)]))['streams'][0]
    assert s['codec_name']=='h264' and s['pix_fmt']=='yuv420p' and s['width']>=256
    return int(s['nb_read_frames'])
result=[]
for label,ev,original,sh in [('jepa-cpu','cpu',orig/'cpu_goal/results','jepa-cpu.sh'),('jepa-native','tt',orig/'vla-run-L0lPeq/results','jepa-native.sh'),('jepa-original-chip','tt',orig/'vla-run-L0lPeq/results','jepa-original-chip.sh'),('jepa-known-good','tt',orig/'vla-run-L0lPeq/results','jepa-known-good.sh')]:
    folder=root/label/'results'
    if not (folder/'episodes.jsonl').exists():continue
    historical={(r['suite'],r['task_id'],r['episode']):r for r in rows(original/'episodes.jsonl')}
    for r in rows(folder/'episodes.jsonl'):
        file=folder/r['video'] if r.get('video') else None
        if not file or not file.is_file():continue
        key=(r['suite'],r['task_id'],r['episode'])
        old=historical[key]
        id='jepa-'+ev+'-'+r['suite']
        if any(v['id']==id for v in result):continue
        frames=probe(file)
        assert frames==1+r['policy_steps']
        matched=all(old[k]==r[k] for k in ['suite','task_id','episode','init_state_index','env_seed','np_seed','noise_seed_base','success','policy_steps'])
        side=root/(id+'.json')
        side.write_text(json.dumps({'original_record':old,'replay_record':r,'first_state_matches':old['first_call']['state']==r['first_call']['state'],'first_executed_actions_match':old['first_call']['executed']==r['first_call']['executed'],'frames':frames,'movie_sha256':hashlib.sha256(file.read_bytes()).hexdigest()},indent=2))
        result.append(dict(id=id,model='VLA-JEPA',train='pretrained',eval=ev,seed=r['env_seed'],initial_state=r['init_state_index'],label=r['suite']+' · '+('CPU' if ev=='cpu' else 'NPU')+' 평가',scope=f"LIBERO task {r['task_id']}, {r['task']}. 이미지·손목 카메라 매 스텝 기록. 초기 상태 인덱스와 첫 로봇 상태를 원 기록과 대조했다.",steps=r['policy_steps'],success=r['success'],matched=matched,hash_checked=False,expected_steps=old['policy_steps'],expected_success=old['success'],reference='comparison.json',reference_key='prior/comparison.json',video=str(file),source=str(root/sh),sources=[str(sim/'libero_client.py'),str(root/'jepa-cpu/cpu_policy.py') if ev=='cpu' else str(sim/'policy_server.py'),str(root/'verify_extra.py')]+([str(root/'jepa-cpu-runtime.txt')] if ev=='cpu' else []),record=str(side),frames=frames))
for run in ['hopper-original']:
    holder=root/run
    if not (holder/'result.json').is_file():continue
    meta=json.loads((holder/'result.json').read_text())
    original=Path(meta['video'])
    f=holder/'hopper-h264.mp4'
    if not f.exists():
        subprocess.run(['ffmpeg','-v','error','-threads','2','-i',str(original),'-c:v','libx264','-threads','2','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart','-an','-y',str(f)],check=True)
    frames=probe(f);assert meta['frames']==frames and len(meta['returns'])==1
    previous=json.loads((orig/'hopper_sfpi/outcome.json').read_text())['best']['best_score']
    achieved=meta['returns'][0]
    result.append(dict(id='hopper-npu',model='Hopper SAC',train='tt',eval='tt',scope=f'320프레임 학습한 동일 SAC 체크포인트와 기록 당시 seed 10001. 원래 평가 보상 {previous:.6f}, 재촬영 {achieved:.6f}. 성공 임곗값 없이 누적 보상을 보고한다.',label='Hopper-v5 · NPU 평가',steps=frames,success=None,return_value=achieved,seed=10001,reference='outcome.json',reference_key='prior/hopper_sfpi/outcome.json',video=str(f),source=str(holder/'record_hopper.py'),sources=[str(holder/'run.sh'),'/tmp/tt-readiness-rl/ttrl/train/record.py',str(root/'verify_extra.py')],record=str(holder/'result.json'),frames=frames,matched=None,hash_checked=False))
tmp=root/'manifest.tmp'
tmp.write_text(json.dumps(result,indent=2,ensure_ascii=False));tmp.replace(root/'manifest.json')
print([(r['id'],r['steps'],r['success']) for r in result])
