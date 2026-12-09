"""데이터 저장 경로와 헤드리스 실행에 필요한 환경 변수를 설정한다.

ROOT는 코드가 있는 작업 폴더, DATA는 모델·데이터·캐시를 모을 경로이다.
이 모듈을 가져오면 맨 아래의 configure()가 실행된다.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("VLA_DATA_ROOT", "/data"))


def configure():
    """캐시·헤드리스 렌더링·CPU 스레드·LIBERO 자산 경로를 현재 프로세스에 설정한다."""
    os.environ["HF_HOME"] = str(DATA / "huggingface")
    # GUI 창 없이도 모델 입력용 카메라 영상은 필요하므로 EGL로 화면 밖 렌더링을 한다.
    # 실제 렌더러가 GPU인지 CPU 소프트웨어인지는 실행 환경에 따라 정해진다.
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("EGL_PLATFORM", "surfaceless")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # 제어기의 작은 행렬 계산에 수십 개 CPU 스레드를 쓰면 오히려 느려진다.
    # 이 프로세스의 스레드 수만 제한하며 시스템 전체 설정은 바꾸지 않는다.
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("LP_NUM_THREADS", "2")
    os.environ.setdefault("TT_LOGGER_LEVEL", "ERROR")
    config_dir = DATA / "libero_config"
    os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)
    config_dir.mkdir(parents=True, exist_ok=True)
    import yaml

    benchmark = ROOT / "third_party/LIBERO/libero/libero"
    sys.path.insert(0, str(ROOT / "third_party/LIBERO"))
    paths = {"benchmark_root": str(benchmark), "bddl_files": str(benchmark / "bddl_files"),
             "init_states": str(benchmark / "init_files"), "datasets": str(DATA / "libero"),
             "assets": str(benchmark / "assets")}
    content = yaml.safe_dump(paths)
    path = config_dir / "config.yaml"
    if not path.exists() or path.read_text() != content:
        import tempfile

        # 여러 작업 프로세스가 동시에 시작해도 반쯤 쓴 설정을 읽지 않도록 한 번에 교체한다.
        with tempfile.NamedTemporaryFile(mode="w", dir=config_dir, delete=False) as temporary:
            temporary.write(content)
            temporary_path = temporary.name
        os.replace(temporary_path, path)


configure()
