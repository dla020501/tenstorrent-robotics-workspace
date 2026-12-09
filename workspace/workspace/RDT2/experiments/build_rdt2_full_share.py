"""Add the complete local RDT2 port source snapshot beside the runnable Qwen comparison."""
import json
import shutil
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import nbformat


def main():
    repo = Path('/workspace/workspace/RDT2')
    root = Path('/data/s2/minseok/rdt2-assets/share/rdt2_porting_share')
    full = root / 'full_porting_code'
    full_repo = full / 'RDT2'
    root.mkdir(parents=True, exist_ok=True)
    if full.exists():
        shutil.rmtree(full)
    source_zip = repo / 'share/rdt2_qwen_cpu_npu_minimal.zip'
    with ZipFile(source_zip) as archive:
        for name in archive.namelist():
            relative = Path(*Path(name).parts[1:])
            target = root / 'qwen_comparison' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(name))
    tree = root / 'qwen_comparison/TREE.txt'
    tree.write_text(tree.read_text().replace('rdt2_qwen_cpu_npu_minimal/', 'qwen_comparison/'))

    tracked = subprocess.run(['git', 'ls-files', '-z'], cwd=repo, check=True,
        capture_output=True).stdout.decode().split('\0')
    modified = set(subprocess.run(['git', 'diff', '--name-only', '-z', 'HEAD'], cwd=repo,
        check=True, capture_output=True).stdout.decode().split('\0'))
    source_suffixes = {'.py', '.cpp', '.hpp', '.h', '.c', '.sh', '.json', '.yaml', '.yml', '.toml', '.cfg', '.ini', '.cmake'}
    origin = {}
    for relative in tracked:
        if not relative:
            continue
        if relative.startswith(('examples/', 'deploy/')):
            continue
        path = repo / relative
        if path.suffix not in source_suffixes and not (relative.startswith('requirements') and path.suffix == '.txt'):
            continue
        target = full_repo / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        origin[str(target.relative_to(full))] = '[수정: 기존 RDT2 작업 트리]' if relative in modified else '[기존: upstream RDT2]'

    omitted_tools = []
    for directory in ['tenstorrent', 'experiments']:
        for path in (repo / directory).rglob('*'):
            if not path.is_file() or '__pycache__' in path.parts:
                continue
            if directory == 'experiments' and (path.name.startswith(('build_', 'annotate_qwen_', 'extend_qwen_')) or
                path.name in ['finalize_qwen_share_bundle.py', 'finalize_qwen_minimal_share.py']):
                omitted_tools.append(str(path.relative_to(repo)))
                continue
            if path.suffix not in source_suffixes | {'.patch', '.txt'}:
                continue
            relative = path.relative_to(repo)
            target = full_repo / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            origin[str(target.relative_to(full))] = '[신규: 포팅/학습/검증 코드]'

    compile_root = repo / 'outputs/tenstorrent/fusion_compile'
    manifests = 0
    for path in compile_root.rglob('*'):
        if not path.is_file() or path.suffix not in {'.cpp', '.hpp', '.h', '.json'}:
            continue
        if path.suffix == '.json':
            data = json.loads(path.read_text())
            if not isinstance(data, dict) or not data.get('kernels') or not all(
                isinstance(kernel, dict) and 'path' in kernel and 'sha256' in kernel for kernel in data['kernels']):
                continue
            manifests += 1
        relative = path.relative_to(repo)
        target = full_repo / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        origin[str(target.relative_to(full))] = '[신규생성: 커널 실행 설정]' if path.suffix == '.json' else '[신규생성: 컴파일러 출력 소스]'

    # 실제 CPU 기준 학습에서 쓴 소스 중 현재 RDT2 작업 트리와 다른 파일만 보존합니다.
    cpu_reference = Path('/data/s2/minseok/rdt2-assets/evidence/official_recipe_20261116/upstream_cpu')
    cpu_overrides = []
    for relative in tracked:
        if not relative or not (cpu_reference / relative).is_file() or not (full_repo / relative).is_file():
            continue
        if (cpu_reference / relative).read_bytes() == (full_repo / relative).read_bytes():
            continue
        target = full / 'cpu_recipe_overrides' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cpu_reference / relative, target)
        base = subprocess.run(['git', 'show', 'HEAD:' + relative], cwd=repo, check=True, capture_output=True).stdout
        origin[str(target.relative_to(full))] = '[기존: CPU 기준에 사용]' if target.read_bytes() == base else '[수정: CPU 기준/추적 연결]'
        cpu_overrides.append(relative)

    sdk = Path('/workspace/repos/tt-metal')
    sdk_modified = [name for name in subprocess.run(['git', 'diff', '--name-only', '-z', 'HEAD'], cwd=sdk,
        check=True, capture_output=True).stdout.decode().split('\0') if name]
    for relative in sdk_modified:
        target = full / 'tt_metal_modified' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sdk / relative, target)
        origin[str(target.relative_to(full))] = '[수정: 기존 TT-Metal SDK]'

    assets = Path('/data/s2/minseok/rdt2-assets/evidence/official_recipe_20261116')
    for name in ['expert_config.json', 'active_parameter_names.json', 'dataset_config.yaml']:
        target = full / 'recipe_config' / name
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(assets / name, target)
        origin[str(target.relative_to(full))] = '[설정: 실제 학습 레시피]'

    readme = '''전체 RDT2 포팅 코드

이 폴더는 작업 중인 RDT2 포팅/학습/검증 소스 전체의 스냅샷입니다.
Qwen 비교용으로 필요한 파일만 추린 ../qwen_comparison/과 구분합니다.
코드 전체를 제공하는 폴더이며, 데이터·가중치·SDK 바이너리까지 넣은 실행 이미지가 아닙니다.

기존/수정/신규 구분
- RDT2/의 기존 모델·데이터·학습 기반 코드: upstream RDT2에 있던 파일.
- RDT2/models/rdt/attention.py, models/rdt_runner.py, rdt/dataset.py, train.py:
  현재 작업 트리의 기존 파일 수정본. 이 수정 전체의 작성자를 특정한다는 의미는 아닙니다.
- RDT2/tenstorrent/: 새 포팅 구현·직접 작성한 커널·컴파일 정의·검증 코드.
- RDT2/experiments/: 실제 CPU/NPU 학습·추론·오차 진단·시뮬 실험 코드.
- RDT2/outputs/tenstorrent/fusion_compile/: 생성된 커널 소스와 실행 설정만 포함.
- cpu_recipe_overrides/: 실제 CPU 기준 학습에서 현재 작업 트리와 다르게 사용한 소스.
- tt_metal_modified/: 현재 SDK에서 수정된 13개 파일의 전체 소스.
각 파일의 구분은 TREE.txt에 표시했습니다. 신규/수정은 upstream 대비 분류이며 작성자 보증이 아닙니다.

어떤 파일을 실행하는가

1. 지금 Qwen CPU/NPU 오차 비교를 재현하려면
   이 폴더가 아니라 ../qwen_comparison/qwen_cpu_npu.ipynb를 실행하세요.
   settings.json과 SDK·가중치를 준비한 뒤 Restart Kernel and Run All Cells를 선택합니다.
   이것이 공유 패키지에서 새로 실제 실행해 검증한 진입점입니다.

2. 전체 모델 구현을 보려면
   RDT2/tenstorrent/official_recipe_conditioner.py: 현재 Qwen vision/language 연결.
   RDT2/tenstorrent/ttml_qwen_vision.py / ttml_qwen_language.py: Qwen 구현.
   RDT2/tenstorrent/official_recipe_fm.py / autocast_fm.py / ttml_fm.py: FM action expert.
   RDT2/tenstorrent/gradient_accum.py / clip_grad.py / offloaded_adamw.py: 학습 보조 구현.
   RDT2/tenstorrent/train_vq.py / vq_data.py / rvq_*.py: VQ/RVQ 경로와 학습 실행.
   RDT2/tenstorrent/kernels/: 직접 작성한 C++/TT-Lang 커널.
   RDT2/tenstorrent/compile_fusion.py: TT-Lang 커널을 TT-Metal 소스로 생성하는 코드.

3. 현재 공식 레시피 학습의 진입점은
   NPU: RDT2/experiments/run_official_recipe_rotary_matched_native.py
   CPU: RDT2/experiments/run_official_recipe_cpu.py
   추적 연결: RDT2/experiments/official_recipe_trace.py
   CPU 기준 소스는 RDT2/를 별도 복사한 다음 cpu_recipe_overrides/를 겹쳐 구성할 수 있습니다.
   실제 코드에서는 CPU 기준 폴더를 자산 경로의 upstream_cpu로 참조합니다.
   recipe_config/는 이 실행에서 쓰는 expert 구조·학습 파라미터 이름·데이터 설정입니다.

4. 다른 학습/검증 경로는
   RDT2/tenstorrent/train_fm.py: 원시 데이터 shard 기반 FM trainer.
   RDT2/tenstorrent/verify_*_device.py: 연산/gradient/업데이트 장치 검증.
   RDT2/experiments/rdt2_sim/: CPU/NPU 정책 비교, 시뮬 worker, rollout 실험.
   예: evaluate_policy.py, evaluate_cpu_weights_native.py, matched_cpu_rollout.py.

전체 소스 폴더의 실행 조건
이 폴더의 학습/실험 스크립트는 원래 서버의 절대 경로, 물리 NPU 번호, 데이터/초기화 파일을 유지했습니다.
이름이 비슷한 과거 진단·실패 분석·다른 정밀도 경로도 포함합니다. 전부가 현재 권장 실행 경로는 아닙니다.
새 서버에서는 각 파일의 경로·장치 설정과 데이터/가중치/실험 초기화 파일을 준비해야 합니다.
현재 학습 진입점을 단순 실행하면 원래 경로의 산출물을 기다리거나 기존 실행 상태 검사에서 중단될 수 있습니다.
이 전체 학습 스택을 새 서버에서 재구축·완주한 것으로 표시하지 않습니다.
CPU/NPU 전체 학습과 시뮬을 ZIP 생성 과정에서 새로 시작하지 않았습니다.

SDK 변경
TT-Metal 기준 commit: 36dc937428db9506c924b6f3f6e490fdbc656377.
tt_metal_modified/ 아래 파일을 이 SDK 기준의 대응 경로에 적용하고 SDK 공식 절차로 재빌드할 때 참고하세요.
변경에는 Qwen demo의 patch embedding 경로, native dtype 유지, BF16 이항 연산/gradient,
cross-entropy 역전파, FP32-master AdamW 및 beta power 처리 등이 있습니다.
일부 수정은 학습 경로용이므로 Qwen 동결 추론에 모두 필요한 것으로 해석하면 안 됩니다.
기존 패치 형식 소스도 RDT2/tenstorrent/patches/에 포함했습니다.

재현 기준
RDT2 기준 commit: 0797b4c65e588e088d41602685e00dc2bc95852f.
RDT2-VQ checkpoint revision: ec7e7f3aa4259224481c3cbd5816cc3f35354bec.
FM 학습 설정은 Qwen을 동결하고 action expert를 학습합니다.
Qwen CPU/NPU 비교는 그 전체 파이프라인 중 영상/언어 특징 경로만 실행한 것입니다.
FM 학습·역전파·optimizer·로봇 rollout의 성공을 Qwen 오차 비교로 입증하지 않습니다.

포함하지 않은 것
가중치/학습 데이터/기존 실험 결과·로그/venv·SDK 바이너리/웹 대시보드.
ZIP/문서/노트북을 만드는 정리 도구는 모델 포팅 코드가 아니므로 제외했습니다.
포팅과 무관한 upstream 하드웨어 제어 예제·배포 도구도 제외했습니다.
소스 파일의 라이선스/저작권 표시는 유지했으며, 원본 라이선스 전문은 ../qwen_comparison/README_ko.txt에 있습니다.
'''
    (full / 'README_ko.txt').write_text(readme)
    origin['README_ko.txt'] = '[문서]'
    origin['TREE.txt'] = '[문서]'
    lines = ['full_porting_code/', '실행 안내: README_ko.txt. Qwen 비교 실행은 ../qwen_comparison/qwen_cpu_npu.ipynb.', '']
    directories = set()
    for relative in sorted(origin):
        path = Path(relative)
        for depth in range(len(path.parts)-1):
            directory = '/'.join(path.parts[:depth+1])
            if directory not in directories:
                lines.append('    '*depth + path.parts[depth] + '/')
                directories.add(directory)
        lines.append('    '*(len(path.parts)-1) + path.name + '  ' + origin[relative])
    (full / 'TREE.txt').write_text('\n'.join(lines) + '\n')

    (root / 'README_ko.txt').write_text('''RDT2 포팅 공유 패키지

qwen_comparison/ : 실행·출력이 포함된 Qwen CPU/NPU 비교 패키지.
full_porting_code/ : Qwen, FM, 학습, 역전파, optimizer 보조, 시뮬 검증 및 SDK 수정의 전체 소스.

바로 실행할 것은 qwen_comparison/qwen_cpu_npu.ipynb 하나입니다.
qwen_comparison/settings.json에서 환경·장치·가중치 경로를 설정하고,
가중치가 없으면 그 폴더에서 download_checkpoint.py를 한 번 실행합니다.
그다음 노트북을 열고 Restart Kernel and Run All Cells를 선택하세요.

Qwen 비교는 전체 RDT2 포팅 중 vision/language 특징 추출 부분을 떼어 실행한 것입니다.
full_porting_code/에는 FM expert와 학습·시뮬 코드도 별도로 있습니다.
전체 코드 폴더의 원본 실험 경로는 자동 이식하지 않았습니다. 해당 README에서 필요한 준비와 진입점을 확인하세요.

기존/수정/신규 구분과 코드 역할은 각 폴더의 README_ko.txt와 TREE.txt에 표시했습니다.
결과 로그·대용량 가중치·학습 데이터는 넣지 않았으며 Qwen 노트북 실행에 필요한 공통 입력은 유지했습니다.
''')
    (root / 'TREE.txt').write_text('''rdt2_porting_share/
    README_ko.txt
    TREE.txt
    qwen_comparison/
        qwen_cpu_npu.ipynb       ← 비교 실행 시작: 출력 포함
        settings.json           ← 실행 전 수정
        run_cpu.py / run_npu.py  ← 노트북이 호출
        tenstorrent/            ← 비교에 필요한 포팅 부분
        outputs/                ← 필수 커널 소스·실행 설정
        evidence/input.pt       ← 동일 입력
        README_ko.txt / TREE.txt
    full_porting_code/
        RDT2/
            tenstorrent/        ← 전체 포팅 구현·커널·연산 검증
            experiments/        ← 학습·추론·시뮬·오차 진단
            models/rdt/         ← 기존 RDT2 모델 및 수정본
            rdt/                ← 기존 학습/데이터 코드 및 수정본
            vqvae/              ← 기존 RVQ action tokenizer
            configs/ / scripts/ / requirements/
            outputs/tenstorrent/fusion_compile/ ← 생성된 커널 소스·실행 설정 전체
        cpu_recipe_overrides/   ← 실제 CPU 기준 소스 차이
        tt_metal_modified/      ← 기존 SDK에서 수정된 13개 소스
        recipe_config/          ← 실제 학습 레시피 설정
        README_ko.txt / TREE.txt ← 전체 파일별 기존/수정/신규 구분
''')

    for path in full.rglob('*.py'):
        compile(path.read_text(), str(path), 'exec')
    notebook = nbformat.read(root / 'qwen_comparison/qwen_cpu_npu.ipynb', 4)
    nbformat.validate(notebook)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == 'code']
    assert len(code_cells) == 5 and all(cell.execution_count is not None for cell in code_cells)
    assert not [output for cell in code_cells for output in cell.outputs if output.output_type == 'error']
    assert (full_repo / 'tenstorrent/official_recipe_fm.py').is_file()
    assert (full_repo / 'experiments/run_official_recipe_rotary_matched_native.py').is_file()
    assert (full_repo / 'experiments/rdt2_sim/evaluate_policy.py').is_file()
    assert len(sdk_modified) == 13
    archive = repo / 'share/rdt2_porting_code_with_qwen_comparison.zip'
    files = sorted(path for path in root.rglob('*') if path.is_file() and '__pycache__' not in path.parts)
    with ZipFile(archive, 'w', ZIP_DEFLATED, compresslevel=6) as bundle:
        for path in files:
            bundle.write(path, root.name + '/' + path.relative_to(root).as_posix())
    with ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        assert not any(name.endswith(('.log', '.o', '.d', '.html', '.png', '.svg', '.mp4')) for name in bundle.namelist())
        assert not any('CPU_raw.pt' in name or 'NPU_raw.pt' in name for name in bundle.namelist())
    print(json.dumps({'zip': str(archive), 'bytes': archive.stat().st_size, 'files': len(files),
        'full_source_Python_files': len(list(full.rglob('*.py'))),
        'SDK_modified_sources': len(sdk_modified), 'runtime_kernel_manifests': manifests,
        'CPU_recipe_source_overrides': cpu_overrides,
        'comparison_notebook_outputs_preserved': True, 'new_training_or_rollout_executed': False}, ensure_ascii=False))


if __name__ == '__main__':
    main()
