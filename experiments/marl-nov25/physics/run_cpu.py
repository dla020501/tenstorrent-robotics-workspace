from pathlib import Path
from tt_isaac import mujoco_batch16_control_timing as benchmark
benchmark.folder=lambda: Path('/data/s2/minseok/marl-nov25/physics/fastcpu')
benchmark.cpu()
