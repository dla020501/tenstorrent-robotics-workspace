"""검증용 C++ 수정본을 로드한다. 원본 배포 휠 파일은 덮어쓰지 않는다.

전체 PyTorch/XLA·TT-MLIR 재빌드와 이 작은 ATen C++ 확장은 구분한다.
수정된 ELU/CELU·SELU·AvgPool2d와 정밀도 보존 sum/mean을 XLA에 등록한다.
"""
import hashlib
import importlib.metadata
import os
from pathlib import Path

from .paths import OUTPUTS

SOURCE = Path(__file__).parent / 'csrc/tt_xla_nn_fixes.cpp'
BUILD = OUTPUTS / 'reproduction/nn_kernel_fixes_20261020/native-build'
_loaded = None


def load(*, build=True):
    """이 프로세스의 XLA 커널을 교체한다. 입력·기울기를 CPU로 옮기지 않는다."""
    global _loaded
    if _loaded is not None:
        return _loaded
    import torch
    import torch_xla
    versions = (torch.__version__, torch_xla.__version__, importlib.metadata.version('pjrt-plugin-tt'))
    expected = ('2.11.0+cpu', '2.9.0+gited8a445', '1.5.0.dev20260831000501')
    if versions != expected:
        raise RuntimeError(f'검증한 배포 조합만 허용합니다: {versions!r} != {expected!r}')
    BUILD.mkdir(parents=True, exist_ok=True)
    name = 'decplm_tt_xla_nn_' + hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:12]
    library = BUILD / (name + '.so')
    if not library.exists():
        if not build:
            raise RuntimeError(f'먼저 C++ 수정본을 빌드해야 합니다: {library}')
        from torch.utils.cpp_extension import load as build_extension
        os.environ.setdefault('MAX_JOBS', '1')
        os.environ.setdefault('CXX', '/usr/bin/g++')
        # ATen 헤더와 설치된 libtorch만 사용한다. XLA/TT-MLIR 전체 빌드는 아니다.
        build_extension(name, [str(SOURCE)], extra_cflags=['-O1', '-g0'],
                        build_directory=str(BUILD), is_python_module=False, verbose=True)
    else:
        torch.ops.load_library(str(library))
    _loaded = str(library)
    return _loaded


def autoload():
    """별도 환경의 .pth에서 호출한다. 실패하면 원본 커널로 계속하지 않는다."""
    try:
        os.environ.setdefault('PJRT_DEVICE', 'TT')
        os.environ.setdefault('XLA_STABLEHLO_COMPILE', '1')
        return load(build=False)
    except Exception as error:
        raise SystemExit('로컬 XLA 수정본 자동 로드 실패: '+str(error)) from error


if __name__ == '__main__':
    print(load())
