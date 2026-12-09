"""Construct a local publication index. Distinguish policy task measures from reduced tasks and controls."""
from pathlib import Path
import hashlib,json,subprocess
def build(root,models,episodes,assets):
    def files(items):
        return [str(i) for i in items if (root/i).is_file()]
    def raw(x):return json.loads((root/x).read_text())
    protocols={
        'human':dict(target='HITR 가구 재배치',target_measured=False,reported='원 HITR 성공률 미측정. 별도 원본 PhysX 평지의 전신 동작 추적은 관절각 오차와 골반 높이를 기록.',eligible_hit_rate_episodes=0,successful_episodes=None,code=files(['human.py','human_frames.py','human_motion.py','human_motion_sim.py','human_motion_video.py','human_camera_probe.py','fetch_human_motion.py']),raw=files(['records/human.json','records/human-public-frames.json','records/human-real-motion.json','human-tracking.csv','records/human-motion-videos.json','records/blockers.json'])),
        'divla':dict(target='DiVLA 논문의 실제 robot manipulation',target_measured=False,reported='별도 Gym ALOHA TransferCube, 보상 4로 인계 완료. 실제 훈련창은 Cook rice, 공개 Qwen2-VL + 새 UNet·융합층.',eligible_hit_rate_episodes=0,successful_episodes=None,code=files(['dex.py','dex_transfer.py','dex_sim.py']),raw=files(['records/divla.json','records/divla-transfer-roll.json','records/aloha-harness-control.json'])),
        'dexvla':dict(target='DexVLA Stage-3 실제 robot manipulation',target_measured=False,reported='별도 Gym ALOHA TransferCube, 보상 4로 인계 완료. Stage-1 247텐서 로드, 학습한 final_layer.linear의 weight와 bias 미포함.',eligible_hit_rate_episodes=0,successful_episodes=None,code=files(['dex.py','dex_transfer.py','dex_sim.py']),raw=files(['records/dexvla.json','records/dexvla-key-audit.json','records/dexvla-transfer-roll.json','records/aloha-harness-control.json'])),
        'edge':dict(target='kScale EdgeVLA 저자 체크포인트 성능',target_measured=False,reported='LIBERO Object task 0 / initial state 0 / seed 7. 공식 S3 객체 404. 공개 범용 가중치와 새 projector, 시험용 7-action-bin 디코더.',eligible_hit_rate_episodes=0,successful_episodes=None,code=files(['edge_train.py','edge_roll.py','sim_eval.py','sim.py']),raw=files(['records/edge.json','records/blockers.json'])),
        'flow':dict(target='Adroit hammer-v0',target_measured=True,reported='원본 FlowPolicy 모델과 Adroit hammer 과제. 로컬 CPU 128회 기준 체크포인트에서 실제 동작 2개 미니배치로 마지막 층 2회 갱신. 배포된 논문 학습 체크포인트의 재현율은 미측정.',eligible_hit_rate_episodes=len(models['flow']['rollouts']),successful_episodes=sum(x['success'] for x in models['flow']['rollouts']),code=files(['flow.py','flow_roll.py','flow_physics.py','flow_replay_video.py','expert_control.py','expert_sim.py']),raw=files(['records/flow.json','records/flow-roll.json','records/flow-videos.json','records/flow-expert-control.json'])),
    }
    protocols['flow']['parameter_breakdown']=dict(full_policy=255757787,normalizer=336,including_stats=255758123,updated_readout=13338)
    for n,r in protocols.items():
        r['other_assets']=files([Path('weights')/(n+'-'+v+'.pt') for v in ('cpu','tt')])
        r['episodes']=[x for x in episodes if x['model']==n]
        if n=='human':
            r['reduced_physx_tracking']=models['human'].get('separate_native_tracking',[])
            r['other_assets']+=files([Path('weights')/('human-motion-'+v+'.pt') for v in ('cpu','tt')])
        for row in r['episodes']:
            assert (root/row['video']).is_file() and (root/row['trajectory']).is_file()
    vrl=raw('records/flow-expert-control.json');control=[]
    for item in vrl['rows']:
        p=root/item['video']
        probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=codec_name,width,height,nb_read_frames,r_frame_rate','-of','json',str(p)]))['streams'][0]
        assert int(probe['nb_read_frames'])==201
        with p.open('rb') as f: sha=hashlib.file_digest(f,'sha256').hexdigest()
        control.append(dict(model='VRL3',scope='Adroit harness only',path=item['video'],sha256=sha,bytes=p.stat().st_size,**probe))
    source_lookup={'numeric':'results.json','paired_trajectories':'records/paired-trajectory-fp32.json','cohort_rows':'episodes.csv','tracking_rows':'human-tracking.csv','downloads':'downloads.json','hardware':'records/active-chip-mapping.json','hlo':'records/hlo-audit.json','original_repos':'records/provenance.json'}
    for k,v in source_lookup.items():
        if k!='downloads':assert (root/v).is_file()
    return dict(last_update_utc='2026-11-29',by_policy=protocols,scope='Six matched 2-step real head SGD training experiments across five named policies. Head contractions and SGD on physical Blackhole; rest of policy/loss/physics uses CPU.',policy_episode_count=len(episodes)+len(models['human'].get('separate_native_tracking',[])),controls=dict(FlowPolicy_Adroit=dict(source='records/flow-expert-control.json',model='separate released VRL3 expert',rollouts=vrl['rows'],verified_videos=control),DiVLA_and_DexVLA_ALOHA=dict(source='records/aloha-harness-control.json',model='separate task-trained ACT, previously counted as ACT',verified=raw('records/aloha-harness-control.json'))),raw=source_lookup,verified_policy_videos=assets)
