# Tenstorrent 로보틱스 연구 실험

Tenstorrent Blackhole에서 로보틱스 정책 21종의 원본 PyTorch·JAX 실행과 NPU 포팅을 비교한 실험 저장소입니다. 모델별 비교표에 학습 범위, CPU와 NPU에서 측정한 결과, rollout 성공 여부를 기록했습니다.

| 연구 자료 | 링크 |
|---|---|
| 21종 비교표 | [CPU·NPU 결과 보기](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/viewer/policy_comparison/results) |
| 포팅 코드와 연구 평가 | [실험별 수치와 실행 코드](https://blackhole-vla-training.dla6415.chatgpt.site/native-port#matrix) |
| 시뮬레이터 rollout | [영상 13개](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/tree/main/rollouts) · [영상별 실험 조건](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/blob/main/reports/rollout-videos.csv) |
| 텐서와 학습 결과 | [공개 데이터셋과 복원 예제](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results) |
| 외부 가중치와 데이터 | [배포처와 접근 조건](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/blob/main/sources/download-sources.csv) · [파일별 다운로드와 SHA-256](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/blob/main/sources/file-hash-matches.csv) |
