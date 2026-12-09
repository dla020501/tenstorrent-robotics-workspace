# Blackhole 한 칩과 AMD EPYC의 causal attention 지연시간

2026년 11월 29일, 크기 `[1,8,S,64]`의 BF16 Q/K/V를 입력으로 사용하는 causal scaled dot-product attention forward를 측정했다. PyTorch와 TTNN에 동일한 입력을 제공했다. 모델 가중치 학습, Q/K/V 투영, 출력 투영, KV-cache 디코딩, 전체 정책 네트워크, 시뮬레이션은 측정 범위 밖이다.

| 토큰 수 | CPU BF16 4T | CPU FP32 4T | TT BF16 상주 | TT BF16 호스트 왕복 | TT MAE | TT 최대 절대오차 |
|---:|---:|---:|---:|---:|---:|---:|
|64|0.0650 / 0.0671|0.0643 / 0.0705|0.0514 / 0.0558|0.2129 / 0.2208|0.005301|0.05810|
|256|0.4842 / 0.4943|0.4629 / 0.4707|0.0666 / 0.0701|0.3415 / 0.3526|0.003195|0.05036|
|1024|4.9013 / 4.9362|4.6980 / 4.7719|0.1677 / 0.1820|0.8773 / 0.9140|0.001818|0.05879|
|2048|16.3368 / 16.5012|15.7644 / 15.9064|0.3850 / 0.4308|1.6801 / 1.7722|0.001335|0.05181|

표의 시간은 동기 호출의 p50 / p95(ms)다. TTNN 0.82.0 기본 `scaled_dot_product_attention` 프리필을 Blackhole 한 칩에서 실행했다. PyTorch 2.14.1+cpu의 BF16과 FP32 각각에서 CPU flash SDPA 디스패치를 확인했다. CPU 기준 오차는 같은 BF16 값을 FP32로 올려 CPU math SDPA로 구했다. 모든 입력 크기에서 TT 비유한 출력은 0개였다. 최대 절대오차는 0.0504–0.0588이었다. 입력값, 오차 분포의 요약 통계와 원소 수는 `measurements.json`에서 확인할 수 있다.

- 주 실험의 호스트는 AMD EPYC 9354P의 논리 CPU 56–59(서로 다른 물리 코어 24–27)를 사용했다. CPU intra-op 4 / inter-op 1. 하나의 칩을 단독 잠그고 `TT_VISIBLE_DEVICES=29`로 선택했다. 드라이버가 연 PCIe 장치 ID는 21이었다. 환경 구성은 `bench.log`에 있다.
- 입력마다 각 모드를 준비하고 첫 호출을 개별 기록했다. 12번 워밍업한 뒤, 64개의 반복 블록에서 CPU BF16, CPU FP32, TT 상주, TT 왕복 순서를 블록별로 섞었다. 측정값 1,024개와 워밍업 192개가 `samples.csv`에 있다. 첫 관측 시간은 이전의 영구 JIT 캐시가 영향을 줄 수 있다. 백분위수 계산에서 첫 관측값과 워밍업은 제외했다.
- 상주 조건은 사전에 장치 DRAM에 넣은 타일형 BF16 Q/K/V를 받아 장치에 출력을 남긴다. 각 측정/워밍업의 시작 직전과 완료 직후에 장치를 명시적으로 동기화했다. 타이머에 종료 동기화를 포함했다. 왕복 조건은 호출당 CPU 입력 세 개의 `from_torch`, 장치 연산, BF16 결과의 `to_torch` 및 동기화를 포함한다. CPU 결과는 호스트에 있다.

## 32개 물리 코어까지 사용한 CPU 대조

| 토큰 수 | CPU BF16 8T | CPU BF16 16T | CPU BF16 32T | 32T 중앙값 / TT 상주 | 32T 중앙값 / TT 왕복 |
|---:|---:|---:|---:|---:|---:|
| 64 | 0.05939 / 0.06450 | 0.03946 / 0.04190 | 0.04146 / 0.04336 | 0.806× | 0.195× |
| 2048 | 8.51645 / 10.15523 | 5.75323 / 5.81554 | 3.55114 / 4.22586 | 9.223× | 2.114× |

각 설정은 물리 코어당 1스레드를 사용했다. 별도의 전역 벤치마크 파일 잠금 아래, 동일 해시의 BF16 입력으로 각 구성에서 12회 워밍업 후 64회 연속 측정했다. 토큰 64개에서는 16/32코어 CPU가 상주 TT보다 빨랐다. 2,048개에서는 32코어 CPU와 비교해도 TT의 p50이 상주 9.22배, 호스트 왕복 포함 2.11배 빨랐다. CPU 입력과 출력이 호스트에 있는 응용에는 마지막 열이 대응한다. 실험은 단일 시스템에서 이 두 끝점의 고정 shape에 대해 수행했다.

## 칩 안에서 기록한 타임스탬프

주 실험의 stock 0.82.0 wheel은 `TT_METAL_DEVICE_PROFILER` 실행 시 Tracy-enabled build가 필요하다는 예외로 종료했다. 실시간 콜백을 등록한 독립 실행도 shape당 64회 호출 후 수신/드롭 카운트가 모두 0이었다. 따라서 이 wheel의 장치 전용 시간은 미측정이다. 위 표는 0.82.0의 동기화된 실측 경과시간이다.

별도 changh95 Metalium 번들(`44d66500520`)에서 같은 Q/K/V의 해시를 검증하고 동일 연산·장치에 대한 프로파일을 수집했다. 활성 import 경로의 메타데이터는 `0.75.0rc10.dev2726+g44d66500520`, 함께 배포된 site-packages 메타데이터는 `0.65.2.dev11169+g44d66500520`이다. `bundle-identity.json`에 실제 로딩한 shared object SHA256을 기록했다. 매 길이마다 5개의 동기 호출과 12,000개 RISC zone 이벤트를 수집했다. 각 호출별로 칩의 첫 kernel-zone 시작과 마지막 kernel-zone 종료 사이의 차이를 CSV 헤더 1350 MHz로 환산했다. 개별 zone은 동일 칩·코어·RISC·timer ID·호스트 실행 번호로 짝이 맞는지 검사했다. 첫 호출 이후 네 호출의 중앙값은 64/256/1024/2048 토큰에서 각각 7.57/16.44/139.20/422.07 μs였다. 이 보충 측정은 위 0.82.0 표와 서로 다른 빌드를 사용했다. [Tenstorrent profiler skill](https://github.com/tenstorrent/skills/blob/fb21b800c5b4aa6351efd9110b7bc3d4eaae74f3/plugins/tt-debug-tools/skills/tt-profiler/SKILL.md)

## 재실행과 원시 자료

- `bench.py`와 `run.sh`가 주 측정의 실제 실행 파일이다. Blackhole, Python 3.12, PyTorch CPU 2.14.1+cpu, TTNN 0.82.0, 해당 버전용 SFPI 7.93.0을 사용했다. `wheel-download.json`에 wheel URL과 SHA256이 있다. SFPI 압축파일 SHA256은 `f1801f6475f6430b5a188e3e8f2da76da6a442e736e0ce2a0211e5e940926878`. 다른 시스템에서는 `run.sh`의 인터프리터, 사용 가능한 CPU/칩 선택기와 lock 경로를 해당 시스템에 맞춰 지정한다. `ATTN_WHEEL_DIR`는 추출한 TTNN wheel의 site 디렉터리를 가리키며, 그 아래 `ttnn/runtime/sfpi`에 일치하는 SFPI가 있어야 한다. [TTNN v0.82.0](https://github.com/tenstorrent/tt-metal/releases/tag/v0.82.0) · [SFPI 7.93.0](https://github.com/tenstorrent/sfpi/releases/tag/7.93.0)
- `./run.sh`가 주 실험을 실행한다. `./cpu_scaling.sh`는 8/16/32개 물리 코어 대조를 수행한다. `cpu_dispatch.py`는 4스레드에서 자료형당 CPU 디스패치를 독립 확인한다. `aggregate.py`는 원시 CSV에서 p50/p95, 입력 해시 일치, 보충 장치 캡처의 zone 쌍을 다시 검증한 뒤 `timing-table.csv`, `device-zones.csv`, `cpu-scaling.json`, `summary.json`을 만든다.
- 0.82.0 타임스탬프 시도는 `./run.sh --profile --lengths 64` 및 `./realtime.sh`에서 재현할 수 있다. 보충 빌드는 `for n in 64 256 1024 2048; do ./bundle_profiler.sh "$n"; done`을 사용했다. 당시 source한 환경 설정을 `bundle-environment.sh`에 포함했다. 다른 장비에서는 해당 번들 설치와 경로 설정이 필요하다. `bundle-profiles/S*/.logs/profile_log_device.csv`가 실제 장치 파일이다.
