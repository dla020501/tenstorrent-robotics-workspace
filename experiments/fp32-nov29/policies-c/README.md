# HumanVLA, DiVLA, DexVLA, EdgeVLA, FlowPolicy의 FP32 액션층 실험

2026-11-29 공개 코드와 가중치를 읽어 실제 모델의 한 층과 역전파, 해당 층의 SGD 갱신을 CPU 및 Blackhole에서 두 번씩 비교했다. 모델 전체, 환경, 학습 상태의 장치 경계는 아래와 같다.

- 정책의 다른 모든 층, loss·bias 산술과 인터페이스는 CPU PyTorch FP32이다. 선택한 층의 행렬곱·가중치 기울기는 물리 Blackhole의 TT-XLA에서 FP32 multiply와 pairwise add로 수행한다. SGD 가중치 업데이트도 동일 칩에 있으며, 워커가 두 스텝 동안 가중치를 보관하고 CPU 모델은 갱신한 미러를 받아 다음 forward에 쓴다. NPU만으로 모델 전체를 학습한 결과가 아니다. 출력·기울기·업데이트 오차는 FP32 텐서로 계산한다. counts의 backward_input은 입력 기울기를 요청하는 층에서만 발생한다.
- HumanVLA의 공식 학생 체크포인트 전체를 strict 로드하고 마지막 1024→28 읽기층을 사용했다. 입력은 seed 33의 합성 관측 8개이며 두 차례 업데이트는 각각 2샘플, 표적은 0이다. 교사 DAgger 태스크를 학습한 것이 아니다. 원본 HITR 엔트리포인트는 CPU PhysX까지 도달해 카메라의 CUDA primary context에서 중단됐다. 센서를 꺼서 원인을 분리한 시도도 필요한 HITR 물체 점군이 누락돼 종료됐다. HSSD 원본 샘플에 대한 익명 HTTP 요청은 401이었다. 성공률을 집계할 에피소드가 없다.
- DiVLA와 DexVLA는 저자 DexVLA 저장소의 UNet action expert / ScaleDP-L expert와 실제 세 카메라 robot demo 47, 48을 사용한다. Qwen2-VL-2B를 FP32로 불러와 frozen CPU로 계산했다. 저자 FiLM과 fusion을 그대로 쓰되 훈련된 fusion 가중치는 없어 seed 51을 썼다. DiVLA는 UNet conditioning combine, DexVLA는 final_layer.linear가 실험 대상이다. DexVLA 공개 Stage1 247개 텐서가 일치했다. 누락 목록은 records/dexvla-key-audit.json에 있다. 학습 대상인 final_layer.linear의 weight와 bias 둘 다 누락됐고, 시작 시 최대 절댓값은 0.0312495567이었다. 기존 코드가 BF16으로 고정한 time embedding을 양쪽 모두 FP32로 계산했다.
- Dex·Di의 저자 smart_eval_agilex.py에 포함된 FakeRobotEnv를 직접 호출해 랜덤 이미지, 제로 상태, step의 None 반환을 확인했다. 진짜 AgileX 물리 태스크의 성공률은 알 수 없다. 별도 ALOHA transfer는 실제 MuJoCo 14관절과 top/left_wrist/right_wrist 카메라를 쓰며, 고정 사용자 지시와 계획 문장을 넣고 16개 명령마다 새 관측을 인식한다. 훈련 demo 47은 Cook rice이며 목표는 새로운 TransferCube다. 6개 팔 관절은 좌우의 절대 목표값을 대응시키고 gripper만 demo 범위를 [0,1]로 선형 변환했다. 형태·카메라·태스크·행동 매핑이 모두 달라 논문 성공률 재현으로 쓰기 어렵다.
- EdgeVLA는 kScale 공개 Qwen2-0.5B 기반 모델이다. 공식 배포 tar URL은 404 NoSuchBucket이었다. 공개 DINOv2/SigLIP와 Qwen, 새 projector에서 실제 LIBERO 라벨로 projector 마지막 층을 갱신했다. 원본 predict_action은 Qwen tokenizer를 거부했다. 실험용 경로는 EOS placeholder 7개에 대한 256개 action-bin logits를 사용한다. 새 LIBERO Object rollout은 task index 0(initial state 0, seed 7)에서 매 관측마다 행동을 다시 선택한다. 동명 enfuse/edgevla의 SmolVLA 체크포인트는 다른 모델이다.
- FlowPolicy는 이전 9개 실연·128 미니배치의 로컬 CPU full-policy checkpoint를 양쪽에서 동일하게 시작했다. 새 실험은 2개의 원본 Adroit hammer 실연 창으로 최종 1×1 출력 convolution만 갱신했다. 시간축별 선형 형태는 PyTorch Conv1d와 동일한 가중치/바이어스를 공유한다. 다른 파라미터는 동결했다. Adam으로 모델 전체를 128번 갱신한 이전 실험과 별개다. 실제 Adroit hammer-v0에서 seed 42/43과 네 조합을 평가했다. physics_steps는 GymEnv.step 호출 200회이며, 물리 엔진 내부 substep은 별도다.

공식 고정 커밋·데이터 SHA는 records/provenance.json, 원본/최종 가중치 오차는 records/{human,divla,dexvla,edge,flow}.json, 성공·영상 경로와 Vulkan/에뮬레이션 없는 TT-XLA 위치는 results.json, episodes.csv와 각 worker.json에서 볼 수 있다. 물리엔진과 렌더러의 내부 정밀도는 경사·오차 검증 범위 밖이며 공개 체크포인트가 원래 보관되던 dtype은 훈련 연산 dtype과 별개다. source ZIP 안 vendor/tt_smolvla는 실제 실행한 로컬 TTLinear와 runtime 파일이며, 외부 설치에서는 vendor를 PYTHONPATH에 넣으면 해당 import를 해결할 수 있다.

재실행에는 launch_one.sh 및 base_env.sh의 라이브러리·데이터 경로를 해당 환경에 맞춘다. 인간 정책과 EdgeVLA는 transformers 4.40.1, DexVLA·DiVLA는 4.45.2, NPU 워커는 별도 /opt/venvs/forge Python의 PJRT-TT 1.4.0을 사용했다. 실행 순서는 replay.sh에 있다. 기록된 실제 source를 묶었으며 거대한 공개 모델, 라이선스가 필요한 SDK/물체 데이터는 ZIP에 들어 있지 않다.

Human 공개 영상의 우상단 1인칭 inset 중앙 400×400을 4 Hz로 추출한 15프레임과, 자막과 동일한 저자 HITR_test item 28의 문장 임베딩을 공식 get_action에 추가 입력했다. 프레임 당시의 실제 관절·직전 행동은 영상 파일에 없어 공개 running_mean과 0으로 통제했다. 이 420개 출력 성분의 FP32 비교는 records/human-public-frames.json에 있다.

부가 대조군은 `records/aloha-harness-control.json` 및 `records/flow-expert-control.json`에서 확인할 수 있다. ALOHA 독립 reset으로 초기 카메라+관절각과 qpos+qvel 두 해시를 각각 검증했다. 동일 상태에서 과제용 ACT는 네 조건 모두 보상 4를 달성했다. Adroit에서 별도의 VRL3 원본 전문가는 seed 43의 목표를 달성했다. `videos/native-flow-*.mp4`는 시뮬레이터의 매 제어 틱을 실제 qpos·보상 이력과 대조한 201프레임 영상이다.

`vendor/reproduction`에는 이번 실행에 쓰인 셸 환경과, FlowPolicy의 시작 체크포인트를 원시 실연에서 만드는 이전 학습 스크립트 두 개를 원본 그대로 넣었다. `flow_extended.py cpu`는 `flow_trial.py` 및 `src/FlowPolicy`, `demos/flow`, `generated`가 있는 동일 부모 폴더에서 실행한다. 모델 저장소·데이터·패키지 경로는 README와 records/provenance.json에 기록한 환경을 기준으로 한다. Isaac Gym SDK는 NVIDIA 라이선스와 시스템 설정이 필요하다. CPU 기준 체크포인트는 입력 SHA로 검증한 후 사용한다.

**HumanVLA의 실제 동작과 원본 PhysX 관절 추적 추가 시험.** 저자가 Google Drive로 공개한 retargeted OMOMO largetable 011(171프레임)과 013(186프레임)을 독립적으로 받았다. 논문 GitHub의 15개 강체 상태에서 원본 compute_prop_obs가 실제 223개 proprioception 값을 계산한다. Isaac Gym이 실제로 읽은 동명 28관절·limit와 build_pd_offset_scale로 다음 프레임의 각도를 정규화해 참조 PD 명령을 구성했다. 011에서 겹치지 않는 32개씩 두 배치를 훈련하고 013의 185전이·5,180성분을 평가한다. 원본 2단계 DAgger 교사 행동과 동기화된 영상·텍스트는 이 파일에 들어있지 않다. 두 조건 모두 검정 영상(정규화 -1), 0 텍스트, 직전 참조 PD 명령을 넣었다. 별도 검증에서 고정 conditioning을 캐시한 forward가 공개 전체 get_action과 최대 1e-5 미만임을 확인했다. 이 결과는 records/human-real-motion.json에 별도로 저장했다.

추가 8편의 폐루프는 013의 frame 30/80 포즈에서 원본 AMP humanoid를 실제 Isaac Gym CPU PhysX로 초기화하고 1회 고정 워밍업 후 60개 정책 명령을 각각 실행했다. 평지에 가구가 없고 blind 정책을 사용한다. 2초 관절 MAE와 골반 높이는 물리 추적 지표다. HITR 가구 이동 성공률은 미측정이다. videos/human-motion-*.mp4의 왼쪽은 기록된 15개 PhysX 강체의 실제 위치·쿼터니언에 원본 AMP 형상을 붙인 영상, 오른쪽은 시간에 대응하는 저자 참조 동작이다. 4조합의 초기 상태 바이트가 각 시작점 안에서 일치한다. human-tracking.csv에 원시 조건과 영상 링크, records/human-motion-videos.json에 해시를 기록했다. 공개 HITR Drive는 모션과 물체 점군·URDF를 제공한다. 원본 시각/충돌 기하의 GLB는 HSSD에서도 받아야 한다. use-case별 데이터 접근과 더불어 Isaac Gym 카메라의 CUDA·그래픽 제한이 남는다.

카메라만 독립 실행한 추가 검사에서 Isaac Gym CPU PhysX, 카메라 enable_tensors=False 조건도 확인했다. Graphics device -1이면 생성은 되지만 센서 핸들이 -1이었고, graphics 0이면 CUDA primary context 생성 오류 및 종료 코드 139였다. 원본 HITR 비전 기반 정책에서 단순 CPU 배열로 바꿔도 이 호스트의 카메라 경로는 복구되지 않았다. `human_camera_probe.py`와 logs/human-raw-camera*에 측정했다.

`publication-index.json`은 모델별 논문 원래 과제·해당 지표 측정 여부·이 실험에서 측정한 과제, CPU/TT 4조합 영상과 실제 실행된 코드의 상대경로를 제시한다. `five-fp32-rollouts.zip`은 이 실험의 정책 영상들과 별도 VRL3 대조군 영상 두 편을 그대로 묶는다. 데이터파일 세부 SHA와 저장소 고정 커밋은 records/provenance.json에 있다.

FlowPolicy 시작 체크포인트 `state_dict`에는 관측 인코더 64,832개·동작 모델 255,692,955개·동결 정규화 통계 336개가 있다. 학습 가능한 원래 정책은 255,757,787개이며 통계까지 센 전체 수는 255,758,123개다. 이번에 갱신한 마지막 층은 13,338개다.
