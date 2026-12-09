"""Zip only the executed notebook, runtime source/config/input, code tree and README."""
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import nbformat
import torch


def main():
    repo = Path('/workspace/workspace/RDT2')
    root = Path('/data/s2/minseok/rdt2-assets/share/rdt2_qwen_cpu_npu_minimal')
    previous = Path('/data/s2/minseok/rdt2-assets/share/rdt2_qwen_cpu_npu_review')
    dependencies = json.loads((repo / 'notebooks/qwen_runtime_dependencies.json').read_text())
    notebook = nbformat.read(root / 'qwen_cpu_npu.ipynb', 4)
    nbformat.validate(notebook)
    code = [cell for cell in notebook.cells if cell.cell_type == 'code']
    assert len(code) == 5 and all(cell.execution_count is not None for cell in code)
    assert not [output for cell in code for output in cell.outputs if output.output_type == 'error']
    assert any(output.output_type in ['display_data', 'execute_result'] and 'image/png' in output.get('data', {})
        for cell in code for output in cell.outputs)
    run = root / json.loads((root / 'active_run.json').read_text())['directory']
    torch.set_num_threads(4)
    for side in ['CPU', 'NPU']:
        old = torch.load(previous / 'evidence' / f'{side}_raw.pt', weights_only=True, mmap=True)
        new = torch.load(run / f'{side}_raw.pt', weights_only=True, mmap=True)
        for key in ['input_sha256', 'weight_sha256', 'valid_tokens']:
            assert old['metadata'][key] == new['metadata'][key]
        assert all(torch.equal(a, b) for pa, pb in zip(old['cache'], new['cache']) for a, b in zip(pa, pb))
        for key in ['q_before_rope', 'q_after_rope']:
            assert all(torch.equal(a, b) for a, b in zip(old[key], new[key]))
    assert json.loads((run / 'NPU_execution.json').read_text())['opened_PCI'] == [6]
    (root / 'settings.json').write_bytes((previous / 'settings.example.json').read_bytes())

    files = set(dependencies['python_import_dependency_files'])
    files.update(dependencies['eagerly_loaded_program_manifests'])
    files.update(dependencies['generated_kernel_source_sha256'])
    files.update(f'tenstorrent/kernels/sfpu_{operation}_{part}.cpp'
        for operation in ['linear', 'rms', 'swiglu'] for part in ['reader', 'compute', 'writer'])
    files.update(['run_cpu.py', 'run_npu.py', 'recompute_metrics.py', 'download_checkpoint.py',
        'settings.json', 'evidence/input.pt', 'qwen_cpu_npu.ipynb', 'README_ko.txt', 'TREE.txt',
        'sdk_override/tt-train/sources/ttml/ops/binary_ops.cpp'])
    tree = [
        '실행 진입점: qwen_cpu_npu.ipynb → Restart Kernel and Run All Cells',
        '준비: settings.json 수정 → 가중치가 없으면 download_checkpoint.py 실행',
        'run_cpu.py/run_npu.py는 노트북이 호출합니다. 개별 실행할 필요가 없습니다.',
        '',
        '[기존 기반·외부] Transformers Qwen, TTNN/TTML/TT-Metal SDK: 별도 설치하며 ZIP에는 없습니다.',
        '[수정] 기존 SDK 소스를 수정한 파일',
        '[신규] RDT2 포팅 작업에서 추가한 코드/진입점',
        '[신규·공유수정] 새 포팅 코드에 공유용 경로 처리도 추가',
        '[신규생성] 새 커널 정의에서 컴파일러로 생성한 C++ 코드',
        '[생성·경로수정] 새 커널 실행 설정이며 공유용으로 커널 경로를 변경',
        '[기존입력] 같은 입력을 재현하기 위한 데이터 / [설정] 실행 설정 / [문서] 설명',
        '', root.name + '/']
    directories = set()
    for relative in sorted(files):
        path = Path(relative)
        for depth in range(len(path.parts)-1):
            directory = '/'.join(path.parts[:depth+1])
            if directory not in directories:
                tree.append('    '*depth + path.parts[depth] + '/')
                directories.add(directory)
        if relative.startswith('sdk_override/'):
            label = '[수정] BF16 add/sub/multiply 정확도 설정'
        elif relative == 'tenstorrent/native_program.py':
            label = '[신규·공유수정] 생성 커널 경로를 manifest 기준으로 해석'
        elif relative.startswith('outputs/'):
            label = '[생성·경로수정]' if path.suffix == '.json' else '[신규생성]'
        elif relative == 'evidence/input.pt':
            label = '[기존입력] CPU/NPU 공통 입력'
        elif relative in ['README_ko.txt', 'TREE.txt']:
            label = '[문서]'
        elif relative == 'settings.json':
            label = '[설정] 실행 전 환경 경로/장치 번호 지정'
        elif relative == 'qwen_cpu_npu.ipynb':
            label = '[신규·실행시작] 실제 실행·표·그래프 출력 포함'
        else:
            label = '[신규]'
        tree.append('    '*(len(path.parts)-1) + path.name + '  ' + label)
    (root / 'TREE.txt').write_text('\n'.join(tree) + '\n')
    for relative in files:
        path = root / relative
        assert path.is_file(), path
        if path.suffix == '.py':
            compile(path.read_text(), relative, 'exec')
    for relative in dependencies['eagerly_loaded_program_manifests']:
        path = root / relative
        for kernel in json.loads(path.read_text())['kernels']:
            source = path.parent / kernel['path']
            assert source.is_file() and hashlib.sha256(source.read_bytes()).hexdigest() == kernel['sha256']
    archive = repo / 'share/rdt2_qwen_cpu_npu_minimal.zip'
    with ZipFile(archive, 'w', ZIP_DEFLATED, compresslevel=6) as bundle:
        for relative in sorted(files):
            bundle.write(root / relative, root.name + '/' + relative)
    with ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        assert len(bundle.namelist()) == len(files)
        assert not any(name.endswith(('.html', '.png', '.svg', '.csv', '.log', '.patch')) for name in bundle.namelist())
        assert not any('CPU_raw.pt' in name or 'NPU_raw.pt' in name or '__pycache__' in name for name in bundle.namelist())
    print(json.dumps({'zip': str(archive), 'bytes': archive.stat().st_size, 'files': len(files),
        'executed_notebook_cells': len(code), 'inline_table_and_plot': True,
        'fresh_CPU_NPU_outputs_match_original': True, 'standalone_logs_results_or_duplicates': False}, ensure_ascii=False))


if __name__ == '__main__':
    main()
