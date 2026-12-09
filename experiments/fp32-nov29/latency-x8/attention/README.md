# Gen5 ×8·×1에서 측정한 Blackhole attention

고정한 BF16 Q/K/V와 TTNN 0.82.0으로 causal scaled dot-product attention forward를 실행했다. 각 입력의 shape은 `[1, 8, 토큰 수, 64]`였다. A는 Gen5 ×8, B는 Gen5 ×1인 별도 Blackhole 칩이다. A→B→B→A 순서로 4회 실행하고 각 실행에 4종 길이와 4종 측정 조건을 모두 포함했다. CPU는 같은 EPYC 9354P에서 서로 다른 4개 물리 코어(논리 CPU 56–59)를 고정했다.

| 토큰 수 | ×8 실행 시 CPU BF16 4T | ×8 TT 상주 | ×1 TT 상주 | ×8 TT 왕복 | ×1 TT 왕복 | 왕복 시간 ×1/×8 |
|---:|---:|---:|---:|---:|---:|---:|
|64|0.09326 / 0.13084|0.05366 / 0.05810|0.06341 / 0.06726|0.20713 / 0.21965|0.22929 / 0.23694|1.107×|
|256|0.48397 / 0.49143|0.06667 / 0.06973|0.07537 / 0.08143|0.33688 / 0.34629|0.52287 / 0.53433|1.552×|
|1024|4.89845 / 4.91420|0.16792 / 0.18196|0.17712 / 0.18975|0.86914 / 0.90231|1.76590 / 1.78735|2.032×|
|2048|16.30325 / 16.46169|0.38454 / 0.42396|0.39612 / 0.43897|1.70811 / 1.80767|3.51422 / 3.57353|2.057×|

- 시간의 단위는 ms이고 각 셀은 p50 / p95다. 각 실행은 모드마다 12회 워밍업 후 무작위 순서로 섞어 64회 실측했다. 같은 링크 조건의 두 실행에서 128개의 경과시간을 합쳐 백분위수를 구했다. CPU FP32 대조, p25/p75, 개별 실행 수치는 별도 표에 포함했다. 64토큰의 CPU BF16 4T는 두 ×8 실행에서 p50이 각각 0.1288/0.0661 ms로 변동하여, 그 열의 통합 p50은 민감하다.
- 상주 시간은 계산 장치 메모리에 준비한 입력을 받아 장치에 출력을 남기는 동기 호출이다. 왕복 시간에는 CPU의 Q/K/V 세 개 배치·타일화·전송, 장치 연산, CPU로의 BF16 결과 반환이 포함된다. 모든 TT 호출 직전/직후에 장치를 동기화했고 반환 후 동기화를 타이머에 포함했다. GPU/NPU 커널 자체의 device-only 시간이나 전체 VLA·시뮬레이터 시간은 이 표에서 추정할 수 없다.
- 2,048토큰의 전송량은 입력 6 MiB, 결과 2 MiB다. ×1 왕복 p50은 3.514 ms, ×8은 1.708 ms였다. 두 칩에서 상주 p50 차이는 약 0.012 ms였다. 칩과 슬롯도 서로 달라서 관측 차이 전체를 링크 폭 단일 요인의 인과 효과로 분리할 수 없다.
- 이전 동일 입력을 사용한 CPU BF16 32물리코어 대조의 2,048토큰 p50은 3.551 ms였다. 이번 ×8의 상주는 9.23배, 왕복은 2.08배 빨랐다. ×1 왕복 대비 CPU 시간 비는 1.01배로 거의 같다. 64토큰의 CPU32 p50 0.04146 ms는 이번 ×8 상주 0.05366 ms보다 짧았다. 이 CPU32 자료는 이번 ABBA에 끼워 넣어 측정한 값이 아니다.
- 두 칩과 모든 실행에서 고정 입력 해시와 FP32 기준 오차 집계가 완전히 같았다. 토큰 수 순으로 NPU MAE는 0.005301, 0.003195, 0.001818, 0.001335였다. 최대 절대오차는 0.05036–0.05879, 비유한 출력은 0개였다. 두 디바이스 출력 버퍼를 서로 직접 해싱하지는 않았다.

## PCIe 연결 및 프로세스 증거

| 표기 | 런타임 selector | 벤치 프로세스가 연 노드 | Endpoint | 직결 upstream | 양 끝 협상값 |
|---|---:|---|---|---|---|
|A|29|`/dev/tenstorrent/21`|`0000:c6:00.0`|`0000:c0:01.6`|32.0 GT/s ×8|
|B|27|`/dev/tenstorrent/19`|`0000:c4:00.0`|`0000:c0:01.4`|32.0 GT/s ×1|

`verified_run.py`가 실제 벤치마크 Python 프로세스에서 `open_mesh_device`와 `close_mesh_device` 바깥만 감싸 계측했다. 각 trial에서 open 직전, open 직후, close 직전, close 직후 endpoint와 upstream sysfs 속성을 모두 읽었다. 측정 시작과 완료 시점에 `/proc/self/fd`에서 열린 KMD 파일 6개가 모두 지정된 한 장치를 가리키는지, major/minor와 sysfs BDF까지 검증했다. 네 시점의 `current_link_speed`·`current_link_width`가 다르거나 fd가 다른 칩을 가리키면 실행이 실패한다. 커널 드라이버 로그에 나온 실제 로컬 PCIe id도 독립적으로 확인했다. `hardware-identity.json`에서 두 노드는 동일한 Galaxy Blackhole 보드 시리얼과 서로 다른 ASIC ID를 보고했다. 링크는 강제로 재협상하지 않았다.

## 파일과 재현

- `bench.py`는 앞서 실행된 벤치와 byte-identical하다. SHA256은 `8245df5ec9dc0e876d269649fe3d2cbcc19e69918d86f25866fb7af0bddf367c`이다. `run_matrix.sh`의 `ATTN_WHEEL_DIR`로 0.82.0 / SFPI 7.93.0 설치 경로를 지정하고, CPU/칩이 해당 머신에 존재할 때 `./run_matrix.sh`로 실행한다. `python report.py`가 raw CSV, 입력 해시, 프로세스·링크 증거를 검증한 다음 표와 JSON을 만든다. PyTorch CPU는 2.14.1+cpu였다. [TTNN 0.82.0](https://github.com/tenstorrent/tt-metal/releases/tag/v0.82.0) · [프로파일링 skill](https://github.com/tenstorrent/skills/blob/fb21b800c5b4aa6351efd9110b7bc3d4eaae74f3/plugins/tt-debug-tools/skills/tt-profiler/SKILL.md)
- `measurements.json`은 ×8 두 실행 통합, `measurements-x1.json`은 ×1 두 실행 통합이며 원래 벤치 결과와 동일한 필드 구조를 유지한다. `summary.json`, `comparison.csv`는 가로 비교, `per-trial.csv`는 개별 실행별 p50/p95다. `samples.csv`에는 실제 측정 4,096개와 워밍업 768개가 있다.
- `link-proof.json`은 각 실행의 재검증 가능한 축약 증거다. 네 개 trial 폴더에 해당 프로세스의 `proof.json`, 실제 로그, byte-identical Python 파일, 데이터와 결과가 있다. `prior-cpu32`에는 앞서 수행한 CPU 32개 물리코어 원본과 코드가 있다.
