"""Prepare a relocatable Qwen review package without changing live training sources."""
import ast
import difflib
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import nbformat
from nbconvert import HTMLExporter


def main():
    repo = Path('/workspace/workspace/RDT2')
    destination = Path('/data/s2/minseok/rdt2-assets/share/rdt2_qwen_cpu_npu_review')
    destination.mkdir(parents=True, exist_ok=True)
    original_run = Path('/data/s2/minseok/rdt2-assets/evidence/qwen_kv_live/20261117T062906_092710Z')
    dependencies = json.loads((repo / 'notebooks/qwen_runtime_dependencies.json').read_text())
    source_records = []
    for relative in dependencies['python_import_dependency_files']:
        source, target = repo / relative, destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        source_records.append({'file': relative, 'original_sha256': hashlib.sha256(source.read_bytes()).hexdigest()})
    shutil.copytree(repo / 'tenstorrent/kernels', destination / 'tenstorrent/kernels', dirs_exist_ok=True)
    for relative in dependencies['eagerly_loaded_program_manifests']:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        program = json.loads((repo / relative).read_text())
        for kernel in program['kernels']:
            source = Path(kernel['path'])
            assert hashlib.sha256(source.read_bytes()).hexdigest() == kernel['sha256']
            shutil.copy2(source, target.parent / source.name)
            kernel['path'] = source.name
        target.write_text(json.dumps(program, indent=2) + '\n')

    # 공유 복사본에만 경로 이동 처리를 추가합니다. 연산과 장치 프로그램 구성은 그대로입니다.
    native = destination / 'tenstorrent/native_program.py'
    before = native.read_text()
    anchor = "        self.program = json.loads(Path(manifest).read_text())\n        for kernel in self.program['kernels']:\n"
    assert before.count(anchor) == 1
    after = before.replace(anchor, anchor +
        "            # 공유 폴더를 옮겨도 manifest 옆의 C++ 파일을 찾도록 절대 경로를 복원합니다.\n"
        "            kernel['path'] = str((Path(manifest).resolve().parent / Path(kernel['path']).name).resolve())\n")
    native.write_text(after)
    (destination / 'PORTABILITY_CHANGES.patch').write_text(''.join(difflib.unified_diff(
        before.splitlines(True), after.splitlines(True), fromfile='original/tenstorrent/native_program.py',
        tofile='bundle/tenstorrent/native_program.py')))
    (destination / 'SOURCE_ORIGIN.json').write_text(json.dumps({'original_sources': source_records,
        'bundle_only_source_change': 'native_program.py resolves generated kernel paths relative to its manifest',
        'learned_model_computations_changed': False}, indent=2))

    (destination / 'notebooks').mkdir(exist_ok=True)
    for name in ['qwen_kv_layer_error_ko.ipynb', 'qwen_kv_layer_error_ko.html', 'qwen_kv_layer_error_ko.png',
        'qwen_kv_layer_error_ko.csv', 'qwen_qkv_l1_l2_ko.csv']:
        shutil.copy2(repo / 'notebooks' / name, destination / 'notebooks' / name)
    shutil.copytree(repo / 'notebooks/qwen_npu_annotated_ko',
        destination / 'notebooks/qwen_npu_annotated_ko', dirs_exist_ok=True)
    evidence = destination / 'evidence'
    evidence.mkdir(exist_ok=True)
    for name in ['input.pt', 'CPU_raw.pt', 'NPU_raw.pt', 'CPU_execution.json', 'NPU_execution.json',
        'comparison.json', 'l1_l2_comparison.json']:
        shutil.copy2(original_run / name, evidence / name)
    shutil.copy2(repo / 'LICENSE', destination / 'LICENSE')

    settings = {'checkpoint': 'weights/rdt2_vq', 'cpu_python': '.venv-cpu/bin/python',
        'npu_python': '/path/to/tt-metal-venv/bin/python', 'tt_metal_runtime_root': '/path/to/tt-metal',
        'physical_npu': 0}
    (destination / 'settings.example.json').write_text(json.dumps(settings, indent=2) + '\n')
    (destination / 'settings.json').write_text(json.dumps(settings, indent=2) + '\n')
    original_notebook = nbformat.read(repo / 'notebooks/qwen_kv_layer_error_ko.ipynb', 4)
    common = '''from pathlib import Path
import json
bundle_root = Path(__file__).resolve().parent
settings = json.loads((bundle_root / 'settings.json').read_text())
run_state = json.loads((bundle_root / 'active_run.json').read_text())
'''
    for side, variable in [('CPU', 'cpu_code'), ('NPU', 'npu_code')]:
        cell = next(cell for cell in original_notebook.cells if cell.cell_type == 'code' and
            cell.source.startswith(variable + ' ='))
        code = ast.parse(cell.source).body[0].value.value
        code = common + code
        code = code.replace('Path(__OUTPUT_DIR__)', "bundle_root / run_state['directory']")
        code = code.replace("'/data/s2/minseok/rdt2-assets/rdt2_vq'",
            "str((bundle_root / settings['checkpoint']).resolve())")
        if side == 'NPU':
            code = code.replace("os.environ['TT_VISIBLE_DEVICES'] = '6'",
                "os.environ['TT_VISIBLE_DEVICES'] = str(settings['physical_npu'])")
            code = code.replace("os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'",
                "os.environ['TT_METAL_RUNTIME_ROOT'] = str(Path(settings['tt_metal_runtime_root']).resolve())")
            start = code.index('audit_code = ')
            end = code.index('context = ttml.autograd.AutoContext.get_instance()', start)
            code = code[:start] + '''# 현재 사용자에게 보이는 장치 소유자를 확인합니다. 관리자 권한은 요구하지 않습니다.
owners = []
for process in Path('/proc').iterdir():
    descriptors = process / 'fd'
    if not process.name.isdigit() or not os.access(descriptors, os.R_OK | os.X_OK):
        continue
    for descriptor in descriptors.iterdir():
        if os.path.realpath(descriptor) == '/dev/tenstorrent/' + str(settings['physical_npu']):
            owners.append(int(process.name))
for pid in set(owners):
    command = Path(f'/proc/{pid}/cmdline').read_bytes().replace(bytes([0]), b' ').decode().strip()
    assert command.endswith('/tt-smi'), (pid, command)
''' + code[end:]
            code = code.replace('assert opened == [6], opened', "assert opened == [settings['physical_npu']], opened")
            code = code.replace("assert set(remaining).issubset({'/dev/tenstorrent/6'}), remaining",
                "assert set(remaining).issubset({'/dev/tenstorrent/' + str(settings['physical_npu'])}), remaining")
            code = code.replace('6번', 'settings.json에서 지정한 장치').replace('5번의 기존 학습', '다른 장치의 기존 작업')
            code = code.replace('6번의 소유 상황만', '지정한 장치의 소유 상황만')
            code = code.replace("metadata['mesh_closed'] = True", "metadata['mesh_closed'] = True\nmetadata['transformers'] = __import__('transformers').__version__")
        assert '/data/s2/' not in code and '/workspace/' not in code
        compile(code, side, 'exec')
        (destination / f'run_{side.lower()}.py').write_text(code)

    (destination / 'recompute_metrics.py').write_text('''"""Stored raw tensors only; no TTNN, checkpoint or NPU is used."""
from pathlib import Path
import json
import torch
import pandas as pd


def compare_outputs(folder):
    torch.set_num_threads(4)
    cpu = torch.load(folder / 'CPU_raw.pt', weights_only=True, mmap=True)
    npu = torch.load(folder / 'NPU_raw.pt', weights_only=True, mmap=True)
    for key in ['run_id', 'input_sha256', 'weight_sha256', 'weight_count', 'valid_tokens']:
        assert cpu['metadata'][key] == npu['metadata'][key], key
    length = cpu['metadata']['valid_tokens']
    rows = []
    for layer in range(14):
        pairs = [('Q (RoPE 전)', cpu['q_before_rope'][layer], npu['q_before_rope'][layer]),
            ('Q (RoPE 후)', cpu['q_after_rope'][layer], npu['q_after_rope'][layer]),
            ('K', cpu['cache'][layer][0], npu['cache'][layer][0]),
            ('V', cpu['cache'][layer][1], npu['cache'][layer][1])]
        for kind, reference, actual in pairs:
            reference, actual = reference[:, :, -length:].double(), actual[:, :, :length].double()
            assert reference.shape == actual.shape and torch.isfinite(actual).all()
            delta = actual-reference
            centered_ref = reference.flatten()-reference.mean()
            centered_actual = actual.flatten()-actual.mean()
            rows.append({'층': layer+1, '종류': kind,
                '상대 L1(%)': float(delta.abs().sum()/reference.abs().sum()*100),
                '상대 L2(%)': float(delta.norm()/reference.norm()*100),
                'MAE': float(delta.abs().mean()), '최대 절대차': float(delta.abs().max()),
                'PCC': float(torch.dot(centered_ref,centered_actual)/(centered_ref.norm()*centered_actual.norm()))})
    result = pd.DataFrame(rows)
    result.to_csv(folder / 'recomputed_metrics.csv', index=False)
    return result


if __name__ == '__main__':
    folder = Path(__file__).resolve().parent / 'evidence'
    assert (folder / 'CPU_raw.pt').is_file(), '원시 텐서 포함 ZIP을 사용하세요.'
    table = compare_outputs(folder)
    print(table.to_string(index=False))
    print('14번째 층:')
    print(table[table['층'] == 14].to_string(index=False))
''')
    (destination / 'download_checkpoint.py').write_text('''from pathlib import Path
import json
from huggingface_hub import snapshot_download
root = Path(__file__).resolve().parent
settings = json.loads((root / 'settings.json').read_text())
snapshot_download(repo_id='robotics-diffusion-transformer/RDT2-VQ',
    revision='ec7e7f3aa4259224481c3cbd5816cc3f35354bec',
    local_dir=str(root / settings['checkpoint']))
''')
    (destination / 'requirements_cpu.txt').write_text('''--extra-index-url https://download.pytorch.org/whl/cpu
torch==2.7.1+cpu
transformers==4.51.3
numpy==1.26.4
safetensors==0.8.0
pandas
matplotlib
jupyterlab
nbclient
nbconvert
''')
    env_command = "import importlib.metadata as m,json; print(json.dumps({n:m.version(n) for n in ['torch','transformers','numpy','safetensors']}))"
    observed = {}
    for side, interpreter in [('CPU', '/data/s2/minseok/rdt2-assets/evidence/official_recipe_20261116/cpu_env/bin/python'),
        ('NPU', str(repo / '.venv-train/bin/python'))]:
        observed[side] = json.loads(subprocess.run([interpreter, '-c', env_command],
            check=True, capture_output=True, text=True).stdout)
    observed['tt_metal_commit'] = subprocess.run(['git', '-C', '/workspace/repos/tt-metal', 'rev-parse', 'HEAD'],
        check=True, capture_output=True, text=True).stdout.strip()
    observed['validated_hardware'] = 'one Blackhole Galaxy chip, compute grid 12x10'
    sdk = Path('/workspace/repos/tt-metal')
    sdk_patch = subprocess.run(['git', 'diff', '--binary', '--no-ext-diff', 'HEAD'], cwd=sdk,
        check=True, capture_output=True).stdout
    sdk_status = subprocess.run(['git', 'status', '--short'], cwd=sdk,
        check=True, capture_output=True, text=True).stdout
    (destination / 'SDK_LOCAL_CHANGES.patch').write_bytes(sdk_patch)
    (destination / 'SDK_LOCAL_STATUS.txt').write_text(sdk_status)
    shutil.copy2(sdk / 'LICENSE', destination / 'SDK_LICENSE')
    observed.update(tt_metal_working_tree_clean=not bool(sdk_status),
        tt_metal_local_patch='SDK_LOCAL_CHANGES.patch',
        tt_metal_modified_tracked_files=len(sdk_status.splitlines()), sdk_binaries_included=False)
    (destination / 'environment.json').write_text(json.dumps(observed, indent=2) + '\n')

    cells = [nbformat.v4.new_markdown_cell('''# RDT2 Qwen2.5-VL CPU/NPU 비교 — 공유용 실행 노트북

이 노트북은 실제 CPU 및 NPU 순전파를 다시 실행합니다. 기존 실행의 코드·출력은 `notebooks/qwen_kv_layer_error_ko.ipynb`와 HTML에 보존했습니다.

먼저 루트의 `settings.json`에 CPU/NPU Python 환경, 체크포인트, TT-Metal 경로와 사용할 물리 장치 번호를 설정하세요. 다른 작업이 사용하는 장치를 선택하지 마세요. 이 번들은 특정 서버의 장치 사용 권한을 부여하지 않습니다.

가중치는 포함하지 않았습니다. `download_checkpoint.py`는 검증에 사용한 고정 revision을 받습니다. 입력은 `evidence/input.pt`에 포함돼 있습니다. 연산은 원본 포팅 코드이며, 공유 복사본의 생성 커널 경로만 이동 가능하게 바꿨습니다.

CPU는 Qwen 앞 14층, NPU는 28층을 실행한 뒤 앞 14층을 비교합니다. 표시된 시간은 공정한 속도 벤치마크가 아닙니다. 관측 1건에 대한 수치 검사이며 rollout 검증이 아닙니다.
''')]
    cells.append(nbformat.v4.new_code_cell('''from pathlib import Path
from datetime import datetime, timezone
import json, os, shutil, subprocess
import pandas as pd
from IPython.display import Code, display

# 루트 또는 notebooks 디렉터리에서 열 수 있습니다.
root = Path.cwd()
if root.name == 'notebooks':
    root = root.parent
assert (root / 'settings.json').is_file()
settings = json.loads((root / 'settings.json').read_text())
assert (root / settings['checkpoint'] / 'model.safetensors.index.json').is_file(), 'download_checkpoint.py로 고정 체크포인트를 준비하세요.'
run_dir = root / 'runs' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
run_dir.mkdir(parents=True)
shutil.copy2(root / 'evidence/input.pt', run_dir / 'input.pt')
(root / 'active_run.json').write_text(json.dumps({'directory': str(run_dir.relative_to(root))}))
(run_dir / 'settings_used.json').write_text(json.dumps(settings, indent=2))
print('실행 폴더:', run_dir.relative_to(root))
'''))
    for side in ['cpu', 'npu']:
        cells.append(nbformat.v4.new_markdown_cell(f'## {side.upper()} 실제 실행\n\n아래 출력의 Python 소스가 실제로 실행되는 worker입니다.'))
        code = f'''display(Code(filename=str(root / 'run_{side}.py'), language='python'))
process = subprocess.run([str(root / settings['{side}_python']), str(root / 'run_{side}.py')],
    cwd=root, env={{**os.environ, 'PYTHONPATH': str(root)}}, capture_output=True, text=True, timeout=1200)
(run_dir / '{side.upper()}_stdout.txt').write_text(process.stdout)
(run_dir / '{side.upper()}_stderr.txt').write_text(process.stderr)
assert process.returncode == 0, process.stderr[-16000:]
print(json.dumps(json.loads((run_dir / '{side.upper()}_execution.json').read_text()), ensure_ascii=False, indent=2))
'''
        cells.append(nbformat.v4.new_code_cell(code))
    cells.append(nbformat.v4.new_code_cell('''import sys
sys.path.insert(0, str(root))
from recompute_metrics import compare_outputs
table = compare_outputs(run_dir)
with pd.option_context('display.max_rows', 60):
    display(table)
print('14번째 층:')
display(table[table['층'] == 14])
print('상대 L1 = 100 × Σ|NPU−CPU| / Σ|CPU|')
print('상대 L2 = 100 × ‖NPU−CPU‖₂ / ‖CPU‖₂')
'''))
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
    nbformat.write(notebook, destination / 'notebooks/run_cpu_npu_ko.ipynb')
    (destination / 'README_ko.txt').write_text('''RDT2 Qwen2.5-VL CPU/NPU 비교 자료

1. 결과를 바로 보기
notebooks/qwen_kv_layer_error_ko.html을 브라우저로 여세요.
기존 실제 CPU/NPU 순전파의 코드·출력과 L1/L2 결과를 담았습니다.
기존 실행 노트북은 당시 서버의 경로를 포함한 보존본입니다.
다른 서버에서 실행할 때는 notebooks/run_cpu_npu_ko.ipynb를 사용하세요.

2. 저장된 원시 텐서로 오차만 다시 계산하기
원시 텐서 포함 ZIP을 풀고, Torch·pandas가 있는 CPU Python에서:
  python recompute_metrics.py
체크포인트나 NPU는 필요하지 않습니다. 출력은 evidence/recomputed_metrics.csv에도 저장됩니다.
코드 ZIP에는 용량을 줄이기 위해 CPU_raw.pt/NPU_raw.pt가 빠져 있습니다.

3. CPU/NPU 추론 자체를 다시 실행하기
Linux x86_64 + 호환되는 Tenstorrent Blackhole/TTNN/TTML/TT-Metal 환경이 필요합니다.
검증한 하드웨어와 버전은 environment.json을 확인하세요. SDK와 가중치는 ZIP에 없습니다.
CPU와 NPU는 서로 다른 Python 환경을 사용합니다. NPU SDK는 Tensor API와 C++ 커널 API가 호환돼야 합니다.
CPU 환경 예시:
  python3 -m venv .venv-cpu
  .venv-cpu/bin/pip install -r requirements_cpu.txt
settings.json의 cpu_python, npu_python, tt_metal_runtime_root, physical_npu를 실제 환경에 맞추세요.
NPU 환경에는 environment.json의 호스트 라이브러리와 TTNN/TTML이 필요합니다.
호환되는 기존 SDK 환경을 지정하세요. 이 ZIP은 SDK 빌드·드라이버 설치를 자동화하지 않습니다.
체크포인트 준비(16GB 이상, 고정 revision):
  .venv-cpu/bin/python download_checkpoint.py
이미 같은 체크포인트가 있으면 settings.json의 checkpoint에 그 디렉터리를 지정할 수 있습니다.
Jupyter에서 notebooks/run_cpu_npu_ko.ipynb를 열고 순서대로 실행하세요.
동시에 여러 실행 노트북을 돌리지 마세요(active_run.json을 공유합니다).
NPU는 설정한 물리 장치만 열며, CPU에서는 /dev/tenstorrent 접근을 Landlock으로 차단합니다.
장치 소유자 검사는 현재 사용자에게 보이는 프로세스에 한정되므로 장치 예약 상태를 별도로 확인하세요.

4. 무엇을 직접 포팅했는가
tenstorrent/ 아래는 이번 RDT2 포팅 작업에서 추가한 Python 연결·연산 코드입니다.
ttml_qwen_vision.py: vision encoder / ttml_qwen_language.py: Q/K/V·RoPE·attention·MLP.
ttml_linear.py → sfpu_linear.py → kernels/sfpu_linear_*.cpp는 직접 작성한 projection 경로입니다.
TTML/TTNN/TT-Metal은 Tenstorrent SDK이며 이 ZIP에 SDK 자체를 포함하지 않았습니다.
이 패키지는 Qwen 비교용입니다. 별도의 RDT2-FM 학습 실행 패키지는 아닙니다.
notebooks/qwen_npu_annotated_ko/는 이해를 돕는 한국어 주석 사본이며 실행 의존성이 아닙니다.

5. 재현 조건과 해석
체크포인트: robotics-diffusion-transformer/RDT2-VQ
revision: ec7e7f3aa4259224481c3cbd5816cc3f35354bec
동일 BF16 가중치·원시 입력. Q/K는 RoPE 후, V는 v_proj 후 head 분리 값입니다.
14층 Q: 상대 L1 1.129751%, L2 0.992566%.
14층 K: 상대 L1 0.788646%, L2 0.592770%.
14층 V: 상대 L1 1.757248%, L2 1.964806%.
상대 L1 = 100 × Σ|NPU−CPU| / Σ|CPU|.
상대 L2 = 100 × ‖NPU−CPU‖₂ / ‖CPU‖₂.
원소별 백분율 오차의 평균이나 최종 로봇 행동값 오차가 아닙니다.
이번 관측만의 결과이며, 허용 오차·모든 입력의 동등성·rollout 성공을 입증하지 않습니다.
NPU 코드는 TTML → TTNN → TT-Metal C++ 경로이며 Torch/XLA 변환을 사용하지 않습니다.
CPU는 앞 14층, NPU는 28층 후 앞 14층을 비교하므로 실행 시간을 속도 벤치마크로 읽으면 안 됩니다.

6. 공유를 위한 변경
원본 모델 소스와 학습 작업은 변경하지 않았습니다.
공유 복사본의 native_program.py만 생성 커널의 경로를 manifest 옆에서 찾도록 바꿨습니다.
PORTABILITY_CHANGES.patch와 SOURCE_ORIGIN.json을 확인하세요.
worker의 변경은 경로·장치 선택·장치 검사에 한정됩니다. Q/K/V 모델 연산은 그대로입니다.
CHECKSUMS.sha256은 패키지 파일들의 무결성 목록입니다.
SDK_LOCAL_CHANGES.patch와 SDK_LOCAL_STATUS.txt에는 검증한 SDK의 로컬 수정도 담았습니다.
깨끗한 upstream commit만으로 검증한 환경은 아니며 SDK 바이너리·새 서버의 SDK 재빌드는 포함하지 않습니다.
''')
    print(json.dumps({'staging': str(destination), 'portable_notebook': 'notebooks/run_cpu_npu_ko.ipynb',
        'original_training_sources_changed': False}, ensure_ascii=False))


if __name__ == '__main__':
    main()
