# 공개 수치 결과를 만든 코드

이 디렉터리는 2026-12-09 스냅샷에서 공개 결과를 선별하고 검증할 때 사용한 코드입니다. 분석에 사용한 실제 입력 파일과 내부 색인은 연구 서버에 있습니다. 외부 모델과 데이터는 [공개 카드의 출처 목록](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/blob/main/sources/download-sources.csv)에서 받을 수 있습니다.

| 코드 | 입력과 출력 |
|---|---|
| [inspect_data.py](inspect_data.py) | 스냅샷의 파일 해시와 수치 배열 구조를 조사합니다. |
| [build_numeric.py](build_numeric.py) | 실험 위치, 기록 형식, 필드 이름에 따라 측정값을 선별합니다. 자료형과 모양을 보존한 SafeTensors 멤버를 만들고 중복 제거한 뒤 tar.zst로 압축합니다. |
| [indexes.py](indexes.py) | 실험 원래 경로와 필드에서 압축 묶음과 멤버 해시를 찾는 색인을 생성합니다. |
| [make_updates.py](make_updates.py) | RDT2-FM과 MAPush 등의 확인된 초기값과 완료된 업데이트를 비교합니다. 각 출력에 기준값의 SHA-256을 기록합니다. |
| [reports.py](reports.py) · [rdt_metrics.py](rdt_metrics.py) | 실험 로그에서 수치를 추출하고 시뮬레이터 영상의 해시와 스트림 정보를 확인합니다. |
| [sources.py](sources.py) | 공급자·리비전을 정리하고 공개 배포 파일의 해시와 실험 기록을 비교합니다. |
| [read_result.py](read_result.py) | 공개 색인으로 결과 하나를 찾아 압축을 풀고 해시를 검증합니다. |
| [validate.py](validate.py) · [validate_downloads.py](validate_downloads.py) | 로컬 압축 묶음의 모든 배열을 검사하고, 공개 저장소에서 영상·학습 변화량·rollout 행동 배열을 받아 원본과 대조합니다. |

생성 코드는 원래 서버의 실험 경로와 스냅샷의 `private/hf.db`, `private/files.db`, `private/catalog.sqlite`를 참조합니다. 재생성할 때는 스냅샷 아래 새 작업 디렉터리에 생성 코드를 복사하고 `data/reports`를 준비합니다. 전체 스냅샷을 복원하지 않고 공개 결과를 열람하려면 카드에 있는 `read_result.py` 예제를 사용합니다.

두 검증 스크립트는 환경변수 `RESULTS_WORKDIR`로 원래 작업 디렉터리를 지정할 수 있습니다. `validate_downloads.py`는 `RESULTS_REVISION`에 지정한 공개 리비전에서 자료를 받습니다.
