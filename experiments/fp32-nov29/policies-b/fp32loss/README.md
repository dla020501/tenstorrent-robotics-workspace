# GR00T 및 Octo의 FP32 목적함수 재검증

기존 실험은 LIBERO HDF5의 원래 FP64 action target 때문에 회귀 손실의 차이, 제곱, 평균이 FP64였다. 해당 공개 GGUF 정책에서 추출한 표현에 잔차층을 붙이고, 각각 두 샘플로 학습한다. 이 재실험은 목적함수를 계산하기 전에 target을 FP32로 변환한다. 실제 순전파 입력부터 손실과 파라미터, gradient까지 dtype을 확인한다. 각 단계의 실제 weight 및 bias gradient는 raw evidence에 포함했다.

원래 실험의 CPU/CPU, NPU/NPU, CPU/NPU, NPU/CPU와 동일한 초기 시뮬레이터 상태, 시연 및 노이즈를 사용한다. 폴더, 모델 경로 및 환경 설정은 상위 실험 README를 따른다. 이 디렉터리에서 실행한다.

```sh
mkdir -p results generated clips logs groot octo
FP32_RUN="$PWD/groot" ./run.sh 4 groot-fp32loss residual_policy.py groot
FP32_RUN="$PWD/octo" ./run.sh 6 octo-fp32loss residual_policy.py octo
```
