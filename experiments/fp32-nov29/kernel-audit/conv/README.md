# ACT 영상 투영의 가중치 기울기 진단

LeRobot ACT 공개 체크포인트와 첫 실제 ALOHA 학습 샘플로 CPU에서 영상을 순전파한 뒤, 원 손실의 상류 기울기를 저장했다. 첫 역전파 층인 model.encoder_img_feat_input_proj의 activation, weight, upstream gradient, bias를 inputs/model.encoder_img_feat_input_proj.pt에 담았다. 따라서 해당 층의 진단은 전체 모델이나 시뮬레이터를 설치하지 않고도 같은 텐서로 실행할 수 있다. 다른 ResNet 층의 재현에 쓰는 capture.py는 원본 체크포인트와 진짜 미니배치를 요구한다. 캡처에서는 11월 29일 ACT 원 로그의 vector LayerNorm과 같은 정의를 사용했다.

원본 역전파가 내보낸 StableHLO, 동일 식을 구현한 순전파, CPU 수치, 실패한 드라이버 메시지, SFPU 치환 결과는 traces/와 conv-audit.json에 있다. 일반적인 PyTorch 1×1 forward와 이 레이어의 dInput은 통과한다. 실패하는 경우는 weight gradient가 H×W 전체 크기의 필터를 사용하는 convolution으로 바뀌는 경로다. 실제 TTNN 프로그램 생성 중 reader index metadata 페이지가 사전에 계산한 허용 크기를 넘는다. reader index의 개수는 공간·배치·샤딩에 의존한다. 좁힌 실험에서 얻은 15/16 경계를 전체 Conv2d의 채널 제한으로 일반화할 수 없다.

XLA 1.4.0 컴파일 환경에서 source 및 evidence 압축을 같은 경로에 풀고 실행한다. 기본 칩 19는 CHIP 환경 변수로 변경할 수 있다. 운영체제의 compute 예약을 확인한다. 디스크 경로 대신 다른 위치의 전체 체크포인트와 데이터를 연결할 때에는 ACT_STUDY와 Python 의존 경로를 맞춘다.

```bash
mkdir -p inputs logs traces tmp cache
./run.sh capture.py
./run.sh probe.py 0 dw
./run.sh probe.py 0 forward
./run.sh probe.py 0 dx
./run.sh pointwise.py equivalent
./run.sh pointwise.py vector
./run.sh boundary.py 15
./run.sh boundary.py 16
```

추가 full-pilot은 native LayerNorm, enable_const_eval=false, 비동기 실행 지점의 원인을 보존하는 단일 스레드 autograd로 수행한다. projection은 해당 레이어의 dWeight, pointwise는 네 1×1 레이어의 dWeight, allconv는 21개 Conv2d 레이어의 dWeight와 dInput을 치환한다. 이 경량 치환은 native 행렬 곱을 사용한다. 검증용 순수 FP32 SFPU 가중치 기울기는 pointwise.py의 vector 경로다.

같은 체크포인트·학습 배치로 재실행한 CPU 원본은 전체 51,613,582개 파라미터에서 두 번 모두 유한한 기울기를 냈고 검증 손실은 0.059641에서 0.057566으로 감소했다. NPU의 projection 실험은 다음 reader index 크기 68바이트가 상한 64를 넘었다. 네 개 pointwise를 모두 치환한 실험은 다른 convolution에서 L1 1,395,968바이트로 유효한 width-slicing 구성을 찾지 못했다. 모든 convolution을 치환한 실험은 첫 SGD 실행 후 8,067,887개 기울기와 같은 수의 가중치가 비유한 값으로 바뀌었다. 이 세 NPU 실험에서 rollout에 투입할 유한 체크포인트를 얻지 못했다.

conv-pilot.json은 새 학습 실험과 과거의 20개 LayerNorm 및 21개 convolution 치환 실험을 각각 기록한다. 과거 실험에서는 두 NPU 업데이트의 기울기와 가중치가 모두 유한했다. seed 42의 동일한 ALOHA 초기 상태에서 CPU·NPU 학습과 평가 네 조합은 각각 300스텝에서 최대 보상 2, 성공 0회를 기록했다. archives에 들어간 eval_pilot.py는 유한한 새 체크포인트가 나올 때 쓰기 위해 준비한 코드다. 공식 원학습의 데이터 규모와 반복 수에 대한 재현은 이 측정의 범위 밖이다.
