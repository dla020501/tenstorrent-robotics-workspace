"""Package one executed notebook and only its runtime source/config/input dependencies."""
import json
import shutil
from pathlib import Path

import nbformat


def main():
    repo = Path('/workspace/workspace/RDT2')
    source = Path('/data/s2/minseok/rdt2-assets/share/rdt2_qwen_cpu_npu_review')
    root = Path('/data/s2/minseok/rdt2-assets/share/rdt2_qwen_cpu_npu_minimal')
    root.mkdir(parents=True, exist_ok=True)
    dependencies = json.loads((repo / 'notebooks/qwen_runtime_dependencies.json').read_text())
    required = dependencies['python_import_dependency_files'] + [
        'run_cpu.py', 'run_npu.py', 'recompute_metrics.py', 'download_checkpoint.py', 'settings.json',
        'evidence/input.pt'] + dependencies['eagerly_loaded_program_manifests'] + list(
        dependencies['generated_kernel_source_sha256'])
    required += [f'tenstorrent/kernels/sfpu_{operation}_{part}.cpp'
        for operation in ['linear', 'rms', 'swiglu'] for part in ['reader', 'compute', 'writer']]
    for relative in required:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative, target)
    (root / 'settings.json').write_bytes((source / 'settings.example.json').read_bytes())
    npu = root / 'run_npu.py'
    code = npu.read_text().replace(
        '# 필터는 TTNN/TTML을 불러오기 전에 설정합니다. 물리 settings.json에서 지정한 장치이 논리 0번이 됩니다.',
        '# TTNN/TTML import 전에 장치를 선택합니다. 지정한 물리 칩이 논리 0번이 됩니다.').replace(
        '# 진행 중인 5번 학습은 유지하고 settings.json에서 지정한 장치의 소유 상황만 확인합니다.',
        '# 지정한 장치의 소유 상황을 확인합니다.')
    npu.write_text(code)
    metrics = root / 'recompute_metrics.py'
    code = metrics.read_text().replace("folder = Path(__file__).resolve().parent / 'evidence'",
        "root = Path(__file__).resolve().parent\n    folder = root / json.loads((root / 'active_run.json').read_text())['directory']").replace(
        "assert (folder / 'CPU_raw.pt').is_file(), '원시 텐서 포함 ZIP을 사용하세요.'",
        "assert (folder / 'CPU_raw.pt').is_file(), '먼저 노트북의 CPU/NPU 실행 셀을 실행하세요.'")
    metrics.write_text(code)

    # 이 비교에서 사용하는 TTML residual 덧셈의 정확도 설정을 재구축할 때 필요한 SDK 소스입니다.
    sdk_relative = 'tt-train/sources/ttml/ops/binary_ops.cpp'
    target = root / 'sdk_override' / sdk_relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path('/workspace/repos/tt-metal') / sdk_relative, target)
    notebook = nbformat.read(source / 'notebooks/run_cpu_npu_ko.ipynb', 4)
    notebook.cells[0].source = '''# RDT2 Qwen2.5-VL CPU/NPU 비교

실제 CPU/NPU 실행 코드와 출력, 층별 상대 L1/L2 표·그래프를 담았습니다.
Run All은 같은 체크포인트·원시 입력으로 CPU 및 NPU 추론을 새로 실행합니다.

먼저 README_ko.txt에 따라 SDK·가중치를 준비하고 settings.json에 환경 경로와 사용할 물리 NPU를 지정하세요.
기본 예제 경로는 실행 전에 수정해야 합니다. 표시된 출력은 물리 6번 Blackhole Galaxy에서 실행한 결과입니다.

CPU는 앞 14층, NPU는 전체 28층을 실행한 뒤 앞 14층을 비교합니다. 실행 시간은 공정한 속도 벤치마크가 아닙니다.
입력 관측 1건의 특징값 비교이며 로봇 rollout 성공률이 아닙니다.
'''
    notebook.cells.append(nbformat.v4.new_code_cell('''import io
import matplotlib.pyplot as plt
from IPython.display import Image, display

# 그림은 노트북 출력에만 포함하며 별도 이미지 파일로 저장하지 않습니다.
figure, axes = plt.subplots(1, 2, figsize=(12, 4))
for kind, label in [('Q (RoPE 후)', 'Q after RoPE'), ('K', 'K after RoPE'), ('V', 'V')]:
    subset = table[table['종류'] == kind]
    axes[0].plot(subset['층'], subset['상대 L1(%)'], 'o-', label=label)
    axes[1].plot(subset['층'], subset['상대 L2(%)'], 'o-', label=label)
for axis, metric in zip(axes, ['L1', 'L2']):
    axis.set(xlabel='Layer', ylabel='Relative '+metric+' error (%)', xticks=range(1, 15))
    axis.grid(alpha=.3); axis.legend()
figure.tight_layout()
image_data = io.BytesIO()
figure.savefig(image_data, format='png', dpi=140)
display(Image(data=image_data.getvalue()))
plt.close(figure)
'''))
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            cell.outputs = []
            cell.execution_count = None
    nbformat.write(notebook, root / 'qwen_cpu_npu.ipynb')
    environment = json.loads((source / 'environment.json').read_text())
    environment = {name: environment[name] for name in ['CPU', 'NPU', 'tt_metal_commit', 'validated_hardware']}
    readme = '''RDT2 Qwen2.5-VL CPU/NPU 추론 비교

qwen_cpu_npu.ipynb 하나에 실제 실행 코드와 출력, 층별 L1/L2 표·그래프가 있습니다.
TREE.txt는 이 폴더의 코드트리입니다.

준비 및 실행
1. Linux x86_64에서 호환되는 TT-Metal/TTNN/TTML SDK와 물리 NPU를 준비합니다.
   검증 장치: Blackhole Galaxy 한 칩, compute grid 12x10.
2. CPU 환경을 별도로 준비합니다. 예:
   python3 -m venv .venv-cpu
   .venv-cpu/bin/pip install --extra-index-url https://download.pytorch.org/whl/cpu torch==2.7.1+cpu transformers==4.51.3 numpy==1.26.4 safetensors==0.8.0 pandas matplotlib jupyterlab
3. settings.json에서 cpu_python, npu_python, tt_metal_runtime_root, physical_npu를 지정합니다.
   NPU Python은 TTNN/TTML이 설치된 SDK 환경을 지정합니다. CPU 환경에 SDK를 설치할 필요는 없습니다.
   자신이 사용할 수 있는 유휴 NPU를 지정하세요. 기본 physical_npu=0은 예제 설정입니다.
4. 같은 공개 체크포인트를 준비합니다(16GB 이상, ZIP에는 가중치 미포함).
   .venv-cpu/bin/python download_checkpoint.py
   이미 같은 가중치가 있으면 settings.json의 checkpoint에 그 디렉터리를 지정하세요.
5. 이 폴더에서 Jupyter를 열고 qwen_cpu_npu.ipynb를 순서대로 실행합니다.
   표와 그래프가 노트북에 출력됩니다. raw 출력은 새 runs/실행ID/ 폴더에 생성됩니다.
   active_run.json은 실행할 때 생성됩니다. 여러 노트북을 동시에 실행하지 마세요.
   이후 python recompute_metrics.py로 가장 최근 실행의 지표만 다시 계산할 수도 있습니다.

가중치와 입력
- robotics-diffusion-transformer/RDT2-VQ
- revision ec7e7f3aa4259224481c3cbd5816cc3f35354bec
- 양쪽이 같은 BF16 가중치 및 evidence/input.pt의 같은 영상·토큰을 사용합니다.
- 입력은 실행에 필요하므로 포함했습니다. 과거 CPU/NPU 특징·결과 텐서는 포함하지 않았습니다.

코드 역할
- run_cpu.py / run_npu.py: 실제 CPU 및 NPU 실행 진입점. 핵심 한국어 주석 포함.
- tenstorrent/official_recipe_conditioner.py: vision과 Qwen을 연결.
- tenstorrent/ttml_qwen_vision.py: NPU vision encoder.
- tenstorrent/ttml_qwen_language.py: NPU Q/K/V·RoPE·attention·MLP.
- tenstorrent/ttml_linear.py → sfpu_linear.py → kernels/sfpu_linear_*.cpp: projection.
- kernels/sfpu_rms_*.cpp / sfpu_swiglu_*.cpp: 정규화 및 활성화 커널.
- outputs/tenstorrent/fusion_compile/: 실제 실행에 필요한 생성 C++ 커널과 JSON 실행 설정.
  JSON은 결과 로그가 아니라 커널 경로·shape·buffer·실행 설정이며 모듈 생성 때 읽습니다.
- recompute_metrics.py: 실제 원시 출력에서 상대 L1/L2·MAE·최대차·PCC를 계산.

실행 경로는 TTML → TTNN → TT-Metal C++입니다. Torch/XLA 변환을 사용하지 않습니다.
Torch는 CPU 기준 모델, 가중치/입력 로드, 장치 결과 저장·비교에도 사용합니다.
Python 파일들은 실제 import 의존성을 포함합니다. BF16 고정 추론에 쓰지 않는 추가 커널은 제외했습니다.
이 패키지는 Qwen 추론 비교용이며 FM 학습, LoRA/FP32 실행 모드를 위한 전체 패키지는 아닙니다.

SDK 환경
아래 버전은 검증 환경입니다. SDK·드라이버·venv 바이너리는 포함하지 않았습니다.
'''
    readme += json.dumps(environment, ensure_ascii=False, indent=2) + '\n'
    readme += '''\nSDK의 이 추론 경로에서 쓰는 BF16 residual 연산 설정은 sdk_override/의 binary_ops.cpp에 포함했습니다.
동일한 SDK commit에 이 파일을 덮어쓰고 SDK 공식 절차로 재빌드할 때 참고하세요.
기존 검증 SDK에는 별도 학습 관련 수정도 있었지만 이 동결 추론 패키지에는 그 학습용 소스를 넣지 않았습니다.
새 서버에서 SDK를 깨끗이 재빌드하는 절차 자체를 검증한 패키지는 아닙니다.
SDK 전체 및 의존 헤더는 별도로 필요합니다.

측정 위치와 지표
Q/K는 RoPE 후, V는 v_proj 후 head 분리한 값입니다. attention 계산 전 특징입니다.
상대 L1(%) = 100 × Σ|NPU−CPU| / Σ|CPU|.
상대 L2(%) = 100 × ‖NPU−CPU‖₂ / ‖CPU‖₂.
MAE는 절대차 평균이며 백분율이 아닙니다.
CPU는 앞 14층, NPU는 28층 후 앞 14층을 비교하므로 출력된 시간은 속도 벤치마크가 아닙니다.
관측 1건의 특징 오차이며 최종 행동값 오차나 rollout 성공 여부와 구분해야 합니다.

라이선스
RDT2 원본 저장소: https://github.com/thu-ml/RDT2
Tenstorrent SDK: https://github.com/tenstorrent/tt-metal
원본 소스의 저작권 표시를 유지합니다. 아래에 원본 라이선스 전문을 포함했습니다.
'''
    readme += '\n--- RDT2 LICENSE ---\n' + (repo / 'LICENSE').read_text()
    sdk_license = Path('/workspace/repos/tt-metal/LICENSE').read_text()
    if sdk_license != (repo / 'LICENSE').read_text():
        readme += '\n--- TT-Metal LICENSE ---\n' + sdk_license
    (root / 'README_ko.txt').write_text(readme)
    print(json.dumps({'staging': str(root), 'required_files': len(required),
        'manual_device_kernels': 9, 'raw_results_included': False}, ensure_ascii=False))


if __name__ == '__main__':
    main()
