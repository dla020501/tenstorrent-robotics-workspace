# MAPush 중간 정책 FP32 추가 학습과 교차 rollout

공개 cuboid 100M 체크포인트의 actor·critic 21개 텐서, 10,247개 파라미터를 같은 실제 PhysX 샘플 1,600개로 10회 PPO/Adam 갱신했다. 한 Blackhole에서 PJRT-TT가 정책, PPO, 역전파, gradient clipping, ValueNorm, Adam의 두 모멘트와 갱신을 맡았다. CPU에서는 표준 PyTorch FP32 수학을 사용했다. 시뮬레이터와 하위 보행 제어는 CPU에 있다.

resident_ppo.py와 accurate_ops.py, decplm_mujoco 폴더가 실제 포트다. strict-*-training.json의 기울기와 모멘트, logs/{loss,backward,clip,adam}-strict-xla.mlir로 그래프를 확인할 수 있다. kernel_audit.py가 저장한 logs/kernels-strict-xla는 Metal이 실제로 등록한 커널과 생성된 SFPU 헤더 항목이다. low_bits.py가 FP32 native dot과 벡터 mul/add의 하위 비트 보존을 물리 장치에서 비교했다. IEEE-754 전체 동작의 검증은 이 시험 범위 밖이다.

시행 전 모델과 배치 SHA는 results.json에 있다. strict-fixed-inputs.json에는 1,600개 실제 관측을 통제한 actor·critic·실행 명령 오차가 있다. precision_contract.py의 훈련 오차 집계와 author_updated.py의 300환경 stepwise ledger는 FP32 합계와 마지막 나눗셈까지 명시하고 최종 JSON 직렬화에서만 Python 수로 변환한다. 행별 CSV를 FP32로 다시 누적해 마지막 비트까지 확인했다. 저자 300환경의 성공은 각 환경 첫 종료로 판정한다. 16환경은 독립 4개 seed의 각 4환경이다.

source, evidence, trajectories ZIP을 같은 폴더에 풀어 결과를 볼 수 있다. 새 조건 실행은 빈 결과 폴더에서 replay.sh를 사용한다. MAPUSH_ROOT는 저자 https://github.com/collaborative-mapush/MAPush 의 고정 0e61e1bac03ed42300b48bb988d4a5b87cdee13b 체크아웃이다. sources.json은 upstream 자산 출처와 SHA를 담고 있다. 원본 모델은 results/10-15-23_cuboid/checkpoints/rl_model_100000000_steps/module.pt, 데이터는 data/native-batch-cpu.pt이다. env.sh에는 Py3.12 torch 2.11.0+cpu, torch-xla 2.9, PJRT-TT 1.4, native_runtime.sh에는 라이선스가 필요한 Isaac Gym Preview 4 Py3.8 CPU 실행 환경 설정이 있다. prepare_native.py와 native-port.patch로 CPU용 소스 복사본을 만들고 native/upstream, native/deps, native/official_deps, native/lib/stubs 경로를 준비한다.

선행 실행은 FP32 텐서 검사에 통과했으나 Huber 비교와 clamp 미분의 Python 스칼라 때문에 StableHLO에 FP64 비교가 6개 있었다. FP32 텐서 상수로 교체해 최종 학습을 두 장치 모두 다시 실행했다. 두 구현의 21개 최종 가중치는 장치별로 비트까지 동일했다. CPU 평가와 300환경 TT 평가는 갱신이 완료된 모든 최종 가중치로 수행했다. 16환경 CPU학습→TT 선행 평가는 비트 동일한 CPU 체크포인트를 사용했다. diagnostic 폴더에 이 차이를 보존했다.
