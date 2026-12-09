"""SmolVLA를 Tenstorrent NPU와 LIBERO 로봇 시뮬레이터에 연결하는 패키지.

처음 읽을 때는 model.py → data.py → train.py → batched_evaluate.py 순서를 권장한다.
SmolVLA는 영상(Vision)·언어(Language)·로봇 상태를 받아 행동(Action)을 예측한다.
VLM은 영상과 언어를 이해하는 부분이며, 여기서는 고정하고 행동 예측 부분만 학습한다.
NPU 행렬 연산은 tt_backend.py, CPU 물리 시뮬레이션과 제약 손실은 constraints.py에 있다.
"""
from .runtime import DATA as DATA
from .runtime import ROOT as ROOT
