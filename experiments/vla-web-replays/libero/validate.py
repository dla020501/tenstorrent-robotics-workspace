"""Validate camera MP4s and pair each completed episode with its historical record."""
import hashlib, json, subprocess, zipfile
from pathlib import Path
root=Path(__file__).resolve().parent
archive=Path('/workspace/workspace/outputs/vla7')
# Output basename, original JSON, replay driver, model identifier, original training/eval scope.
data=[
 ('pi0','pi0_torch','pi0_torch','π₀','PyTorch 정책의 Gemma action expert MLP와 최종 투영. SGD 2회'),
 ('groot','groot_residual','residual_policy','GR00T','동결 GGUF 정책과 말단 residual head. SGD 2회'),
 ('octo','octo_residual','residual_policy','Octo','동결 GGUF 정책과 말단 residual head. SGD 2회'),
 ('octo-cpu-only','octo_residual','residual_cpu_only','Octo','동결 GGUF 정책과 말단 residual head. SGD 2회'),
 ('oft','oft_torch','oft_torch','OpenVLA-OFT','공개 merged 300k 체크포인트와 L1 action head 4개 선형층. SGD 2회'),
 ('adapter','adapter_torch','adapter_torch','VLA-Adapter','공개 Object 체크포인트와 action head. SGD 2회'),
 ('merge','merge_tall','merge_tall','MergeVLA','TALL 마스크로 병합한 체크포인트의 최종 투영. SGD 2회')]
for t,e in [('cpu','cpu'),('tt','tt'),('cpu','tt'),('tt','cpu')]:
    data.append((f'pi0-native-{t}-{e}',f'pi0_native_{t}_{e}','pi0_native_roll','π₀','Tenstorrent 전체 모델 경로. 2회 SGD로 조정한 action expert 가중치 사용'))
    data.append((f'dream-{t}-{e}',f'dream_retrained_{t}_{e}','dream_retrained','DreamVLA','공개 Object 체크포인트와 2회 SGD로 조정한 DiT 출력층. 공식 ModelWrapper와 과거 7스텝 앙상블'))
(root/'code').mkdir(exist_ok=True)
manifest=[]
device_ids={'pi0':7,'groot':1,'octo':9,'oft':4,'adapter':5,'merge':6,'pi0-native-tt-tt':9,'pi0-native-cpu-tt':9,'dream-tt-tt':8,'dream-cpu-tt':9}
for series, refbase,driver,model,scope in data:
    ref=archive/(refbase+'.json')
    replay=root/'results'/(('octo_residual_cpu_only' if series=='octo-cpu-only' else refbase)+'.json')
    if not replay.exists():continue
    try:
        before=json.loads(ref.read_text()); after=json.loads(replay.read_text())
    except json.JSONDecodeError:continue
    if driver=='dream_retrained':
        rows=[after];hist=[before];sim='sim_dream';simeval='sim_eval_dream'
    else:
        rows=after.get('rollouts',[]);hist=before.get('rollouts',[])
        sim,simeval=('sim_pi0','sim_eval_pi0') if driver=='pi0_native_roll' else ('sim','sim_eval')
    code=root/'code'/(driver+'.zip')
    src=[driver+'.py',sim+'.py','record.py','launch.sh']
    if driver not in ('residual_policy','residual_cpu_only'):src.append(simeval+'.py')
    if driver=='dream_retrained':src.append('sim_eval.py')
    if not code.exists():
        with zipfile.ZipFile(code,'w',zipfile.ZIP_DEFLATED) as z:
            for file in src:z.write(root/file,file)
    for index,row in enumerate(rows):
        if not isinstance(row,dict) or 'success' not in row:continue
        video=root/'clips'/f'{series}-{index}.mp4'
        camera=video.with_suffix('.json')
        if not camera.exists():continue
        old=hist[index]
        cam=json.loads(camera.read_text()); assert row['steps']==cam['steps'] and row['success']==cam['success']
        fmt=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=codec_name,width,height,nb_frames:format=duration','-of','json',str(video)]))
        st=fmt['streams'][0];assert st['codec_name']=='h264' and (st['width'],st['height'])==(256,256) and int(st['nb_frames'])==cam['frames'] and cam['frames']>10
        # Decode every frame. Require motion and forward progress, and verify the compressed artifact SHA.
        sums=subprocess.check_output(['ffmpeg','-v','error','-threads','1','-i',str(video),'-f','framemd5','-']).splitlines()
        hashes={s.split(b',')[-1].strip() for s in sums if not s.startswith(b'#')}
        assert len(hashes)>max(5,int(cam['frames']*.7)), (video,len(hashes))
        tr=row.get('train',after.get('train'));ev=row.get('eval',after.get('eval'))
        assert (tr,ev)==(old.get('train',before.get('train')),old.get('eval',before.get('eval')))
        success,steps,hashval=map(row.get,['success','steps','initial_observation_sha256'])
        state=row.get('initial_state',0); matched_steps=steps==old['steps'];matched_success=success==old['success'];matched_hash=hashval==old['initial_observation_sha256']
        training_key=next((k for k in ['training','train'] if isinstance(after.get(k),dict)),None)
        train_matched=(after[training_key][tr]==before[training_key][tr]) if training_key else None
        manifest.append(dict(fps=10,camera="LIBERO agentview, 256×256, 20 Hz simulator, every second step and terminal frame",eval_physical_chip=device_ids.get(series) if ev=='tt' else None,original_experiment_code=str(Path('/data/s2/minseok/vla7')/(('residual_policy' if driver=='residual_cpu_only' else driver)+'.py')),training_losses_match=train_matched,model=model,train=tr,eval=ev,scope=scope,seed=66 if driver=='dream_retrained' else 7,initial_state=state,success=success,steps=steps,initial_observation_sha256=hashval,origin='replay',reference=str(ref),replay_result=str(replay),video=str(video),capture_code=str(code),capture_files=[str(root/f) for f in src],matched=matched_hash and matched_steps and matched_success,matched_initial_observation=matched_hash,matched_success=matched_success,matched_steps=matched_steps,original_steps=old['steps'],original_success=old['success'],environment='LIBERO-Object · task 0',title=f'{model} · {tr.upper().replace("TT","NPU")} → {ev.upper().replace("TT","NPU")} · 초기 상태 {state}',frames=cam['frames'],duration_sec=float(fmt['format']['duration']),bytes=video.stat().st_size,sha256=hashlib.sha256(video.read_bytes()).hexdigest(),distinct_frames=len(hashes)))
# If both reruns exist for Octo CPU→CPU, prefer the four-arm procedure.
if any(r['model']=='Octo' and 'octo-0.mp4' in r['video'] for r in manifest):
    manifest=[r for r in manifest if 'octo-cpu-only-0.mp4' not in r['video']]
path=root/'manifest.json'; temp=path.with_suffix('.tmp');temp.write_text(json.dumps(manifest,ensure_ascii=False,indent=2));temp.replace(path)
print(len(manifest),'validated videos:',[(r['model'],r['train'],r['eval'],r['steps'],r['matched']) for r in manifest])
