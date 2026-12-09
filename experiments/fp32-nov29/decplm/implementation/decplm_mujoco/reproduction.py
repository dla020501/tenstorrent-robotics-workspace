"""논문 재현의 목표·근거·현재 통과 조건을 기록한다. 실행 성공과 성능을 구분한다."""
import hashlib
import importlib.util
import json
from datetime import datetime,timezone
from pathlib import Path
from .paths import ROOT,OUTPUTS,HIGH_CHECKPOINT
from .status import read_json
from .evaluation_batches import batch_records
from .evaluation_metrics import transport_context

PAPER_URL='https://arxiv.org/html/2509.14342v3'
PROTOCOL={
 'paper':{'title':'Multi-Quadruped Cooperative Object Transport: Learning Decentralized Pinch-Lift-Move','version':'2509.14342v3','url':PAPER_URL},
 'training':{'simulator':'Isaac Lab / PhysX','parallel_environments':2048,'robots_per_environment':2,'curriculum':['pinch','lift','move'],'domain_randomization':True},
 'evaluation':{'episodes_per_configuration':500,'episode_seconds':14,'linear_velocity_range_m_s':[-.4,.4],'angular_velocity_range_rad_s':[-.4,.4],'height_range_m':[.1,.3],'observation_noise':True,'observation_noise_distribution':'Gaussian in paper; released task uses uniform and quaternion noise','dynamics_randomization':True,'payload_mass_kg':2.,'two_robot_box_size_m':[.5,.4,.7],
               'metrics':['linear velocity RMS error','angular velocity tracking error','height tracking error','payload drop rate','robot collision/fall rate'],
               'open_details':['드롭·리프트 판정의 정확한 임계치와 metric 집계 정의를 배포 평가 코드/보충자료에서 확인해야 합니다.','공개 체크포인트가 논문의 어느 constellation/관측 변형인지 확인해야 합니다.']},
 'acceptance':'원본 조건·정책 변형·정의가 확인된 평가에서 논문 지표를 비교하기 전에는 paper_reproduced를 true로 기록하지 않습니다.'}


def _physx_experiments(directory):
    """선택한 좋은 결과만 남기지 않고 수정 전·후와 다른 seed의 진단을 함께 공개한다."""
    cases=[('evaluation','최초 진단 · PD 단위 오류',1.),
           ('evaluation-isaac-gains','PD 단위만 수정',1.),
           ('evaluation-task-nominal','원본 task 물리 설정 · 정지',1.),
           *[(f'evaluation-task-2kg-seed{s}','task 물리 설정 · 2kg 이동',2.) for s in (42,43,44)],
           ('evaluation-task-2kg-ttnn','TTNN 추론 · 2kg 이동',2.),
           ('evaluation-task-2kg-tt-xla','TT-XLA 추론 · 2kg 이동',2.)]
    rows=[]
    for name,label,mass in cases:
        result=read_json(directory/'physx_reference'/name/'result.json')
        if result is not None:
            rows.append({**result,'id':name,'label':label,'payload_mass_kg':mass,
                         'backend':result.get('backend','cpu'),
                         'artifact_prefix':'/artifacts/reproduction/physx_reference/'+name})
    return rows


def report():
    directory=OUTPUTS/'reproduction'
    preflight=read_json(directory/'original_runtime_preflight.json')
    physx=read_json(directory/'physx_reference/probe-task-nominal.json',read_json(directory/'physx_reference/probe.json',{}))
    optimizer=read_json(directory/'initial_optimizer_diagnosis/result.json',{})
    rows=optimizer.get('results',[])
    experiments=_physx_experiments(directory)
    reference=next((r for r in experiments if r['id']=='evaluation-task-2kg-seed42' and r.get('video')),None)
    if reference is None:reference=next((r for r in experiments if r['id']=='evaluation-task-nominal'),None)
    if reference is None:reference=next(iter(experiments),None)
    original_runtime=importlib.util.find_spec('isaaclab') is not None
    protocol_cases=[]
    for name,label in [('protocol-nominal-control42','마찰 분리·충돌 감시 기준'),('protocol-cpu-clean42','상위 노이즈 없음 / 동역학 무작위화'),
                       ('protocol-cpu-finetune42','2로봇 배포 노이즈 / CPU'),('protocol-cpu-nrobot42','N로봇 배포 노이즈 / CPU'),
                       ('protocol-ttnn-finetune42','2로봇 배포 노이즈 / TTNN'),('protocol-tt-xla-finetune42','2로봇 배포 노이즈 / TT-XLA')]:
        result=read_json(directory/'physx_reference'/name/'result.json')
        if result is not None:protocol_cases.append({**result,'id':name,'label':label,'artifact_prefix':'/artifacts/reproduction/physx_reference/'+name})
    material_videos=[]
    for backend in ['cpu','ttnn','tt-xla']:
        batch_id=f'20261016-material-v2-{backend}-500'
        folder=directory/'evaluation_batches'/batch_id
        result=read_json(folder/'episode-00000/result.json')
        if result is not None and result.get('video'):
            batch=read_json(folder/'batch.json',{})
            material_videos.append({**result,'id':batch_id,'scene_sha256':batch.get('scene_sha256'),
                'artifact_prefix':f'/artifacts/reproduction/evaluation_batches/{batch_id}/episode-00000'})
    native_training_evaluations=[]
    for job in read_json(directory/'native_pool_validation_jobs.json',{}).get('jobs',[]):
        path=OUTPUTS/'jobs'/job['id']/'evaluations/iteration-000004/result.json'
        result=read_json(path)
        if result is not None:
            native_training_evaluations.append({**transport_context(result,stationary=True),'id':job['id'],
                'iteration':4,'artifact_prefix':f'/artifacts/jobs/{job["id"]}/evaluations/iteration-000004'})
    baseline_record=read_json(directory/'native_baseline_job.json',{})
    baseline_id=baseline_record.get('job',{}).get('id')
    baseline_result=read_json(OUTPUTS/'jobs'/baseline_id/'result.json') if baseline_id else None
    native_baseline=({**transport_context(baseline_result,stationary=True),'id':baseline_id,
                      'iteration':0,'artifact_prefix':f'/artifacts/jobs/{baseline_id}'} if baseline_result else None)
    native_pilot=read_json(directory/'native_contract_pilot.json')
    if native_pilot and native_pilot.get('comparison_id'):
        native_pilot={**native_pilot,'comparison':read_json(OUTPUTS/'comparisons'/native_pilot['comparison_id']/'comparison.json')}
    native_policy_videos=[]
    if native_pilot:
        baseline_batch_id=native_pilot.get('baseline_batch',{}).get('id')
        candidates=([('학습 전 원본 정책',baseline_batch_id)] if baseline_batch_id else [])+[
            (f'{e["trained_backend"]} · {e["iteration"]}회 학습',e['evaluation_batch_id'])
            for e in native_pilot.get('policy_evaluations',[]) if e['iteration']==64]
        for label,batch_id in candidates:
            result=read_json(directory/'evaluation_batches'/batch_id/'episode-00000/result.json')
            if result and result.get('video'):
                native_policy_videos.append({**result,'label':label,'id':batch_id,
                    'artifact_prefix':f'/artifacts/reproduction/evaluation_batches/{batch_id}/episode-00000'})
    return {'goal':'논문 성능 재현','status':'원본 실행환경 필요' if preflight and not preflight['passed'] else '진행 중','paper_reproduced':False,
            'updated_at':datetime.now(timezone.utc).isoformat(),'protocol':PROTOCOL,
            'gates':[
             {'name':'원본 Isaac Lab 실행','status':'미충족','detail':'현재 호스트에 NVIDIA GPU와 원본 Isaac Lab Python 런타임이 없습니다. CPU 독립 PhysX의 동작을 별도로 검사하고 있습니다.'},
             {'name':'독립 CPU PhysX 원본 USD 로봇','status':'진단 통과' if physx.get('passed') else '확인 중','detail':f"ovphysx {physx.get('version','—')}에서 원본 자산 로봇 2대·관절 {physx.get('joint_count','—')}개를 {physx.get('steps','—')}스텝 실행. 원본 Isaac Lab과 엔진 버전이 달라 동등성은 추가 대조 대상입니다."},
             {'name':'PhysX 지면·payload 재질 결합','status':'수정 후 3경로 평가 완료','detail':'multiply를 수정한 material-v2 장면에서 CPU/TTNN/TT-XLA 각500회를 완료했습니다. 공통500개 seed의 물성 요청값·잡음·명령·외력과 각 native readback을 검사했습니다. 수정 전 결과는 재질 불일치 진단으로 보존합니다.'},
             {'name':'PPO 초기 설정','status':'원인 분리·수정','detail':'사전학습 체크포인트의 학습률 1.5e-5와 Adam 상태를 기본 복원하도록 수정했습니다. 기존 1e-3 새 Adam 시작은 명시 옵션으로만 재현합니다.'},
             {'name':'공개 PPO 학습 순서','status':'순열·초기 시계·timeout 대조 통과','detail':'공개 storage의 순열 재사용과 초기 counter 무작위화를 적용했습니다. 저장소가 고정한 RSL-RL v2.3.0의 현재 V timeout 보정·GAE와 다른 로봇 실패로 reset되는 정상 로봇의 timeout을 원본 함수로 대조했습니다. 전체 원본 학습·난수열·성능 동등성은 미검증입니다.'},
             {'name':'논문과 공개 critic 구현','status':'설명 정정','detail':'논문은 로봇별 critic을 기술하지만 공개 체크포인트·runner는 공유 critic 하나입니다. 포트만의 불일치라는 이전 설명을 정정하고 배포 코드와 논문 설명을 각각 추적합니다.'},
             {'name':'관측·액션·물리 일치','status':'진행 중','detail':'PhysX 관절 순서·PD 단위·task override를 대조했습니다. MuJoCo는 모터 목표각 clip·자체 충돌·nominal 발 마찰을 수정했습니다. 팔 속도 제한·솔버·재질 결합·전체 무작위화 차이가 남았고 실제 접촉 유지 성능은 미달입니다.'},
             {'name':'Constellation 보상 일치','status':'전달 오류 수정 · 논문 차이 남음','detail':'공개 N로봇 wrapper가 num_points=3/std=0.3을 기본값 1/0.1로 바꾸던 인자 누락을 수정했습니다. 공개 산식·점 크기는 논문 설명과 달라 기존 finetune에 두 항을 추가하는 실험 프로필로 분리했습니다. CPU 1회 업데이트와 원본 함수 대조를 통과했으며 성능 재현은 미확인입니다.'},
             {'name':'보상 산식·native 입력','status':'공개27항 동일 입력 대조 통과','detail':'공개 finetune의 상속 설정·실제 함수27항을 초기 이력과2초/4초 경계 등9개 조건에서 대조했습니다. native5ms 관절 가속도·implicit PD 추정 토크·SDK COM 가속도는 별도로 검사했습니다. 원본 센서·엔진·전체 학습 실행과 논문 성능 동등성은 미검증입니다.'},
             {'name':'native episode·병렬 학습','status':'3경로64회·224episode 평가 완료','detail':'시간·GAE를 원본과 맞춘 CPU/TTNN/TT-XLA의8환경·64회 학습을 완료했습니다. 보존한16/64회 정책6개와 원본을 같은 CPU에서 각32회, 총224회 평가했습니다. XLA 학습 텐서는 NPU에 있지만 논문의2048환경·curriculum·원본 물리 실행과 성능은 미충족입니다.'},
             {'name':'논문 평가 프로토콜','status':'후보 조건 대조 중','detail':'배포 코드의 상·하위 노이즈, 질량·관성·gain·마찰·지속 외력, 초기 base 오차와 무작위 명령 평가를 추가했습니다. 논문 Gaussian 표준편차·정책 변형·드롭/집계 정의는 아직 미확인입니다.'},
             {'name':'논문 수치 성능','status':'미달','detail':'후보32회에서 XLA64회 정책의 선속도 오차는0.208→0.176m/s로 줄었지만 높이 오차는0.106→0.143m로 커졌습니다. CPU/TTNN64회 정책도 개선을 재현하지 못했습니다. 물체 원점 높이와 실제 최저 모서리 이격을 별도로 검사하며 논문 성능 달성으로 간주하지 않습니다.'}],
            'physx_reference_evaluation':reference,
            'physx_diagnostic_experiments':experiments,
            'protocol_experiments':protocol_cases,'evaluation_batches':sorted(batch_records(),key=lambda r:r.get('started_at',''),reverse=True),
            'recorded_policy_parity':read_json(directory/'physx_reference/recorded-policy-parity.json'),
            'reward_contract':read_json(directory/'reward_contract.json'),
            'mujoco_physics_diagnostics':read_json(directory/'mujoco_physics/comparison.json'),
            'material_contract':read_json(directory/'material_contract.json'),
            'paired_conditions_material_v2':read_json(directory/'paired_conditions_material_v2.json'),
            'finetune_reward_frames':read_json(directory/'finetune_reward_frames/result.json'),
            'finetune_rewards':read_json(directory/'finetune_rewards/result.json'),
            'ppo_minibatch_contract':read_json(directory/'ppo_minibatch_contract/result.json'),
            'episode_training_contract':read_json(directory/'episode_training_contract/result.json'),
            'native_contract_pilot':native_pilot,
            'native_contract_policy_comparison':read_json(directory/'policy_comparison_native_v3_32.json'),
            'native_contract_training_summary':read_json(directory/'native_contract_v3_training_summary.json'),
            'native_contract_policy_videos':native_policy_videos,
            'payload_clearance':read_json(directory/'payload_clearance_native_v3_32.json'),
            'original_runtime_preflight':preflight,
            'original_reference_checkout':read_json(directory/'original_reference_checkout.json'),
            'stock_torch_xla_audit':read_json(directory/'stock_torch_xla_20261019/summary.json'),
            'nn_modules_audit':read_json(directory/'stock_nn_extended_20261019/summary.json'),
            'selu_autograd_diagnosis':read_json(directory/'selu_autograd_20261020_v2/result.json'),
            'nn_upstream_sources':read_json(directory/'nn_source_mapping_20261020/report.json'),
            'nn_kernel_fixes':read_json(directory/'nn_kernel_fixes_20261020/report.json'),
            'native_reward_inputs':read_json(directory/'physx_reward_inputs/result.json'),
            'native_ppo_reference':read_json(directory/'native_ppo_reference/result.json'),
            'native_ppo_parity':{backend:read_json(directory/f'native_ppo_parity_{backend}/result.json') for backend in ['cpu','ttnn','tt-xla']},
            'native_reset_validation':read_json(directory/'physx_training_reset/result.json'),
            'native_pool_validation_jobs':read_json(directory/'native_pool_validation_jobs.json'),
            'backend_comparison':read_json(directory/'backend_comparison_material_v2.json'),
            'native_baseline_job':read_json(directory/'native_baseline_job.json'),
            'native_baseline_evaluation':native_baseline,
            'native_training_evaluations':native_training_evaluations,
            'material_v2_videos':material_videos,
            'known_protocol_differences':['기존 scene-evaluation-randomized 장면에는 지면/payload multiply 결합이 누락됐습니다. 수정 전 결과를 보존하고 material-v2 장면으로 재평가합니다.','이전 고정 조건 진단과 새 노이즈·동역학 무작위화 진단을 별도 표로 구분합니다.','새 평가는 14초·무작위 속도/높이·3–10초 재표본·5초 이동 대기·배포 코드의 0.1 dead zone을 명시합니다.','공개 자산 box 크기 0.5334×0.381×0.7m와 논문의 2로봇 box 약 0.5×0.4×0.7m가 다릅니다.','논문은 Gaussian 노이즈를 설명하지만 공개 task는 uniform/Quaternion 노이즈를 사용합니다.','공개 체크포인트의 constellation/cf 변형과 논문 드롭 판정 기준은 아직 확인하지 못했습니다.'],
            'optimizer_npu_validation':read_json(directory/'optimizer_npu_smoke/result.json'),
            'optimizer_diagnosis':[{'mode':r['mode'],'mean_update_kl':r['mean_update_kl'],'final_rollout_kl':r['final_rollout_kl']} for r in rows],
            'evidence':[{'label':'초기 optimizer 동일 rollout 대조','url':'/artifacts/reproduction/initial_optimizer_diagnosis/result.json'},
                        {'label':'기본 PyTorch·자동 미분만 사용한 CPU/TT-XLA 대조','url':'/artifacts/reproduction/stock_torch_xla_20261019/summary.json'},
                        {'label':'최신 배포본 확인·기본 nn52개 버전별 독립 대조','url':'/artifacts/reproduction/stock_nn_extended_20261019/summary.json'},
                        {'label':'기본 ELU 최소 재현 소스','url':'/artifacts/reproduction/stock_torch_xla_20261019/repro_stock_elu_xla.py.txt'},
                        {'label':'ELU 저장 입력/출력 ATen 인자별 대조','url':'/artifacts/reproduction/stock_torch_xla_20261019/elu-arguments.json'},
                        {'label':'CPU PhysX 원본 관절 로봇 진단','url':'/artifacts/reproduction/physx_reference/probe.json'},
                        {'label':'실제 PhysX DOF·상위 관측 joint 순서 대조','url':'/artifacts/reproduction/physx_reference/joint-order.json'},
                        {'label':'실제 관측에 대한 CPU/NPU 추론 출력 대조','url':'/artifacts/reproduction/physx_reference/recorded-policy-parity.json'},
                        {'label':'MuJoCo 모터 목표각·물리 관절 한계의 토크 대조','url':'/artifacts/reproduction/mujoco_control_limit/actuator_contract.json'},
                        {'label':'원본/수정 보상 wrapper 실제 실행 및 논문 차이','url':'/artifacts/reproduction/reward_contract.json'},
                        {'label':'Constellation 보상 활성 구간 CPU 업데이트','url':'/artifacts/reproduction/constellation_cpu_active_smoke/result.json'},
                        {'label':'MuJoCo 자체 충돌·마찰 네 조합의 접촉 유지 진단','url':'/artifacts/reproduction/mujoco_physics/comparison.json'},
                        {'label':'첫 스텝·기울기·몸체 회전의 원본 네 보상 항 대조','url':'/artifacts/reproduction/finetune_reward_frames/result.json'},
                        {'label':'공개 finetune 설정·실제 함수27항·초기/시간 경계 대조','url':'/artifacts/reproduction/finetune_rewards/result.json'},
                        {'label':'공개 storage의 실제 미니배치 순서·나머지 샘플 대조','url':'/artifacts/reproduction/ppo_minibatch_contract/result.json'},
                        {'label':'고정 RSL-RL의 timeout/GAE·로봇별 종료·native 초기 시계','url':'/artifacts/reproduction/episode_training_contract/result.json'},
                        {'label':'RSL-RL v2.3.0 원본 URL·SHA·저장소 pin','url':'/artifacts/reproduction/rsl_rl_v2_3_0_reference/manifest.json'},
                        {'label':'시간/GAE 수정 후 두 x8 NPU 학습·후보 평가 기록','url':'/artifacts/reproduction/native_contract_pilot.json'},
                        {'label':'CPU/TTNN/TT-XLA 각64회 실제 학습·장치 증거 요약','url':'/artifacts/reproduction/native_contract_v3_training_summary.json'},
                        {'label':'학습 전·후224회 후보 평가의 지표·짝지은 구간','url':'/artifacts/reproduction/policy_comparison_native_v3_32.json'},
                        {'label':'기록된 자세·USD 모서리의 실제 기하학적 이격','url':'/artifacts/reproduction/payload_clearance_native_v3_32.json'},
                        {'label':'전체 재현 요구사항별 근거·미충족 항목','url':'/artifacts/reproduction/requirements_audit.json'},
                        {'label':'원본 실행환경·실제 import·공개 가중치 사전 검사','url':'/artifacts/reproduction/original_runtime_preflight.json'},
                        {'label':'수정하지 않은 원본 체크아웃·24개 LFS oid 대조','url':'/artifacts/reproduction/original_reference_checkout.json'},
                        {'label':'실제 PhysX 토크 추정·5ms 가속도·보상 소비 대조','url':'/artifacts/reproduction/physx_reward_inputs/result.json'},
                        {'label':'실제 PhysX rollout의 CPU PPO 단일 update','url':'/artifacts/reproduction/native_ppo_reference/result.json'},
                        {'label':'보존한 native rollout의 CPU update 재생 대조','url':'/artifacts/reproduction/native_ppo_parity_cpu/result.json'},
                        {'label':'실제 native rollout·체크포인트 Adam의 TTNN5 수치 대조','url':'/artifacts/reproduction/native_ppo_parity_ttnn/result.json'},
                        {'label':'동일 PhysX 인스턴스의 반복 reset·물성/이력 검사','url':'/artifacts/reproduction/physx_training_reset/result.json'},
                        {'label':'native CPU/TTNN/TT-XLA 기본15초 학습·최종평가 작업','url':'/artifacts/reproduction/native_pool_validation_jobs.json'},
                        {'label':'실제 native rollout·체크포인트 Adam의 TT-XLA13 수치 대조','url':'/artifacts/reproduction/native_ppo_parity_tt-xla/result.json'},
                        {'label':'native worker 학습의 실행 코드·장면 보존','url':'/artifacts/reproduction/native_pool_runtime_snapshot/manifest.json'},
                        {'label':'동일500개 seed의 backend 차이·짝지은95% 구간','url':'/artifacts/reproduction/backend_comparison_material_v2.json'},
                        {'label':'정지 중 drift를 운반과 구분한 raw 결과 해석','url':'/artifacts/reproduction/native_transport_metric_audit.json'},
                        {'label':'PhysX 지면·payload multiply 누락 수정 전후 대조','url':'/artifacts/reproduction/material_contract.json'},
                        {'label':'공통 16개 episode 실제 무작위화·잡음·명령 일치 검사','url':'/artifacts/reproduction/paired_condition_audit.json'},
                        {'label':'실행 중 평가와 SHA가 일치하는 코드·장면·가중치 보존','url':'/artifacts/reproduction/evaluation_runtime_snapshot/manifest.json'},
                        {'label':'재질 수정 후 평가 코드·장면·가중치 SHA 보존','url':'/artifacts/reproduction/material_v2_runtime_snapshot/manifest.json'},
                        {'label':'재질 수정 후 공통 완료 seed의 물성·잡음·명령 대조','url':'/artifacts/reproduction/paired_conditions_material_v2.json'},
                        {'label':'이전 장면 전체 공통 완료 seed 조건 대조','url':'/artifacts/reproduction/paired_conditions_old_scene_all_completed.json'},
                        {'label':'batch32 실제 관측 TTNN 추론 대조','url':'/artifacts/reproduction/replay-batch32-ttnn.json'},
                        {'label':'batch32 실제 관측 TT-XLA 추론 대조','url':'/artifacts/reproduction/replay-batch32-tt-xla.json'},
                        {'label':'논문 원문 V–VI절','url':PAPER_URL}],
            'runtime':{'isaaclab_importable':original_runtime,'nvidia_device_nodes':[str(p) for p in Path('/dev').glob('nvidia[0-9]*')]}}


def audit():
    directory=OUTPUTS/'reproduction';directory.mkdir(parents=True,exist_ok=True)
    value=report()
    value['original_checkpoint_sha256']=hashlib.sha256(HIGH_CHECKPOINT.read_bytes()).hexdigest()
    value['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'decplm_mujoco/train.py',ROOT/'decplm_mujoco/training_init.py',ROOT/'decplm_mujoco/physx_reference_scene.py']}
    (directory/'protocol.json').write_text(json.dumps(PROTOCOL,ensure_ascii=False,indent=2))
    (directory/'audit.json').write_text(json.dumps(value,ensure_ascii=False,indent=2))
    print(json.dumps({'paper_reproduced':False,'gates':[(g['name'],g['status']) for g in value['gates']]},ensure_ascii=False))
if __name__=='__main__':audit()
