# 확률 정책과 제어기에서 쓰는 PyTorch 연산의 Blackhole 측정

공개 재현 묶음에는 실행 코드, 원 로그, StableHLO, 입력·출력 해시와 측정 JSON이 있다. 모든 행은 같은 Blackhole 장치 선택 번호 19에서 독립 프로세스로 측정했다. 신호 분산·선형대수에는 FP32 고정 입력을 사용했다. 각 행에서 입력 전송을 동기화한 뒤 PyTorch-XLA 폴백 카운터를 비웠다. 반환된 XLA 텐서가 있어도 실제 연산이 CPU 폴백을 거쳤으면 실행 위치를 별도로 표시했다.

네 개 SPD 6×6 행렬에 대한 Cholesky_ex 및 세 개 우변을 갖는 solve_ex는 CPU 결과와 비트 단위로 같았으나 내부의 해당 ATen 연산이 호스트로 폴백했다. 공개 torch.linalg.qr 및 torch.linalg.solve_triangular에서도 폴백을 관측했다. 공분산의 Cholesky 인자를 미리 주고 다변량 정규분포 log_prob를 계산해도 triangular solve 폴백이 기록됐다. 표준 단변량 정규분포의 24개 로그 확률은 CPU와 비트 단위로 일치했고 폴백 목록은 비어 있었다.

네 클래스 확률의 일반 torch.cumsum에서 마지막 누적값이 CPU 1과 NPU 0.99951171875로 달랐다. 이를 그대로 사용한 사용자 구현 역CDF는 동일 난수 4096개 중 6개 다른 행동을 만들었으며 이 중 3개의 인덱스가 허용 범위를 넘었다. 네 항을 명시적으로 순차 덧셈한 대조 구현은 모든 행동이 일치했다. 공개 torch.multinomial과 Categorical.sample은 별도 확률 샘플링 실험으로, 각각 4096개 추출에서 범위 위반이 없었다. 확률 샘플은 경험분포와 목표의 총변동 거리를 계산했다.

6×6 입력 네 개에 대한 미리 전개한 Cholesky 및 전방 대입은 디바이스에서 폴백 없이 계산됐다. 전방 대입은 원본 CPU triangular solve 대비 최대 오차 2.38e-7, 식을 재구성한 잔차 3.58e-7이었다. 직접 전개한 Cholesky는 원본 CPU 대비 최대 오차 0.00161, 재구성 잔차 0.01163이었다. 이 고정 차원 실험에서는 기울기와 실제 정책 rollout을 평가하지 않았다.

설치된 TT PJRT 1.4.0에서 특이값을 구하는 svdvals 경로는 stablehlo.while을 legalize할 수 없어 실패했다. eigvalsh 및 slogdet는 튜플형 사용자 정의 호출을 Shardy가 처리하지 못했다. 11월 29일에 확인한 tt-mlir의 최신 소스에는 StableHLO While 변환이 추가되어 있다. 최신 바이너리에서 같은 입력이 성공하는지는 미측정이다. 설치된 소스 및 확인한 최신 커밋의 링크, 파일 해시, 선언 줄 번호를 source.json에 담았다.

## 재실행

TT PyTorch-XLA 환경이 있어야 한다. run.sh의 venv 경로 및 장치 19의 전용 예약을 확인한다. 기본 실행은 22개 연산을 순차 측정한다. 아래 명령은 누적 확률 실험을 선택한다.

```bash
./run.sh cdf_boundaries inverse_cdf inverse_cdf_unrolled categorical multinomial
```

source_audit.py는 기록된 커밋의 공식 원본 파일을 다시 조회한다. 모든 연산을 재실행한 뒤 pack.py로 검증 가능한 결과 파일과 ZIP을 만들 수 있다.
