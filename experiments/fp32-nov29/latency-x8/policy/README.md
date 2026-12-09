# PCIe Gen5 ×8에서 MAPush 상위 정책의 입력–행동 지연

공개 MAPush의 상위 정책에서 NPU PPO·Adam 10회로 갱신한 가중치와 실제 Isaac Gym PhysX 롤아웃의 관측·적용 행동을 함께 보관했다. 두 시드의 네 병렬 환경에 대해 첫 80스텝씩 재생한다. B1은 각 시드의 같은 두 번째 환경, B4는 같은 시점에 실행한 네 환경이다. 입력 26개에서 2차원 상위 행동 평균을 구한다. 개별 trace 원본 해시는 data/provenance.json에 있다.

칩 선택자 13이 실제로 연 프로세스의 파일 디스크립터는 /dev/tenstorrent/13 (511:13)이다. 해당 장치의 PCI 주소는 0000:46:00.0이고 바로 위 포트는 0000:40:01.6이다. 초기 준비 직후와 timed loop 직전·직후에 양쪽 포트 모두 32.0 GT/s, 폭 8인지 검사했다. 각 스냅샷에 부팅 ID, 전체 FD와 sysfs 경로, 협상 속도·폭을 보관했다. 측정 도중 조건이 바뀌면 해당 케이스를 거부한다.

각 CPU 및 NPU 백엔드를 별도 프로세스로 실행하고 호스트 코어 40–43과 Torch intra/inter 스레드 1/1을 사용했다. 가중치는 한 번 올린 뒤 장치에 유지한다. 17번 워밍업 후 160번 순서대로 호스트 NumPy 관측을 준비해 정책을 실행하고, torch_xla.sync(wait=True)를 호출한 뒤 NumPy 행동을 호스트로 받았다. CPU와 NPU에 같은 입력을 같은 순서로 제공한다. CSV는 각 호출의 나노초 원기록이고 policy-latency.json은 밀리초 기준 p50, p95, 행동 오차와 실제 전송·실행 횟수다. 시뮬레이션, 정책 서버 IPC, 하위 보행 제어, 렌더링은 타이머 밖이다.

native는 PyTorch 기본 linear와 LayerNorm으로 구성된다. native_no_const_eval은 NPU 상수 평가를 비활성화한다. dot_primitive는 기본 행렬곱과 평균·분산을 직접 계산하는 LayerNorm을 쓴다. vector는 NPU에서 학습·rollout에 사용한 FP32 곱셈과 쌍별 덧셈 식이다. 직접 native 경로는 기본 옵션에서 입력이 달라도 앞선 실험에서 약 1e38의 동일한 행동 벡터를 출력했다. 새 측정의 CPU 및 원기록 행동과의 차이는 각 행에 담았다. 속도와 함께 같은 가중치 CPU 오차 및 원격 기록 행동을 비교해야 한다.

## 재현

policy-latency-replay.zip에 직접 실행에 필요한 가중치와 원관측, 행동, 코드, 원시 측정이 들어 있다. 환경은 Torch 2.11.0+cpu, Torch-XLA 2.9.0, PJRT TT 1.4.0이다. 사용 가능한 Blackhole 장치 및 CPU affinity에 맞춰 run.sh 경로와 장치 선택을 조정한다. 이 측정에서는 13번 칩에 flock으로 계산을 직렬화했다. 이전 공개 실행과 데이터 및 출력 해시를 대조한다. 다른 칩과 시간대에서 얻은 속도 차이에서 PCIe 레인 수의 영향만 분리할 수 없다.

```bash
./suite.sh
```

작은 공개 묶음 policy-latency-compact.zip에는 코드·원시 지연·콘솔 로그·컴파일 그래프·협상 상태가 포함되어 있다. 이전 공개 policy-latency-replay.zip에서 동일한 data/ 가중치와 관측을 가져와 쓸 수 있다. previous/에는 이전 결과의 요약 및 행별 JSON을 둔다.

MAPush 원본은 [공개 저자 리포지토리](https://github.com/collaborative-mapush/MAPush/tree/0e61e1bac03ed42300b48bb988d4a5b87cdee13b)에서 확인할 수 있다. 장치 사용과 정밀도 검토에는 [Tenstorrent skills](https://github.com/tenstorrent/skills/tree/fb21b800c5b4aa6351efd9110b7bc3d4eaae74f3)를 적용했다.
