"""Verify the executed portable package and build code-only / raw-tensor ZIPs."""
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import nbformat
import torch


def main():
    root = Path('/data/s2/minseok/rdt2-assets/share/rdt2_qwen_cpu_npu_review')
    repo = Path('/workspace/workspace/RDT2')
    active = json.loads((root / 'active_run.json').read_text())
    run = root / active['directory']
    torch.set_num_threads(4)
    validations = {}
    for side in ['CPU', 'NPU']:
        original = torch.load(root / 'evidence' / f'{side}_raw.pt', weights_only=True, mmap=True)
        reproduced = torch.load(run / f'{side}_raw.pt', weights_only=True, mmap=True)
        for key in ['input_sha256', 'weight_sha256', 'weight_count', 'valid_tokens']:
            assert original['metadata'][key] == reproduced['metadata'][key], key
        assert len(original['cache']) == len(reproduced['cache']) == 14
        assert all(torch.equal(a, b) for pair_a, pair_b in zip(original['cache'], reproduced['cache'])
            for a, b in zip(pair_a, pair_b))
        for key in ['q_before_rope', 'q_after_rope']:
            assert len(original[key]) == len(reproduced[key]) == 14
            assert all(torch.equal(a, b) for a, b in zip(original[key], reproduced[key]))
        validations[side] = {'actual_new_forward_executed': True, 'all_56_QKV_tensors_bitwise_match_original': True,
            'metadata': json.loads((run / f'{side}_execution.json').read_text())}
    assert validations['NPU']['metadata']['opened_PCI'] == [6]
    notebook = nbformat.read(root / 'notebooks/run_cpu_npu_ko.ipynb', 4)
    nbformat.validate(notebook)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == 'code']
    assert all(cell.execution_count is not None for cell in code_cells)
    assert not [output for cell in code_cells for output in cell.outputs if output.output_type == 'error']
    records = json.loads((root / 'SOURCE_ORIGIN.json').read_text())['original_sources']
    for record in records:
        assert hashlib.sha256((repo / record['file']).read_bytes()).hexdigest() == record['original_sha256']
    (root / 'PORTABLE_VALIDATION.json').write_text(json.dumps({
        'validated_utc': datetime.now(timezone.utc).isoformat(), 'run_id': run.name,
        'executed_notebook_code_cells': len(code_cells), 'notebook_errors': 0,
        'validation': validations, 'original_model_sources_unchanged': True,
        'fresh_machine_SDK_build_tested': False, 'checkpoint_included': False}, indent=2))
    (root / 'settings.json').write_bytes((root / 'settings.example.json').read_bytes())
    with (root / 'ISSUE_REPORT_ko.txt').open('a') as stream:
        stream.write('\nSDK의 로컬 수정 13개도 SDK_LOCAL_CHANGES.patch에 포함했습니다. 깨끗한 upstream SDK만의 결과는 아닙니다.\n')

    output_dir = repo / 'share'
    output_dir.mkdir(exist_ok=True)
    files = sorted(path for path in root.rglob('*') if path.is_file() and
        '__pycache__' not in path.parts and 'runs' not in path.relative_to(root).parts and
        path.name not in ['active_run.json', 'CHECKSUMS.sha256'])
    archives = []
    for variant in ['code', 'with_tensors']:
        included = [path for path in files if variant == 'with_tensors' or
            path.relative_to(root).as_posix() not in ['evidence/CPU_raw.pt', 'evidence/NPU_raw.pt']]
        checksums = ''.join(hashlib.file_digest(path.open('rb'), 'sha256').hexdigest() + '  ' +
            path.relative_to(root).as_posix() + '\n' for path in included)
        archive = output_dir / f'rdt2_qwen_cpu_npu_20261117_{variant}.zip'
        with ZipFile(archive, 'w', ZIP_DEFLATED, compresslevel=6) as bundle:
            for path in included:
                bundle.write(path, root.name + '/' + path.relative_to(root).as_posix())
            bundle.writestr(root.name + '/CHECKSUMS.sha256', checksums)
        with ZipFile(archive) as bundle:
            assert bundle.testzip() is None
        sha = hashlib.file_digest(archive.open('rb'), 'sha256').hexdigest()
        archive.with_suffix('.zip.sha256').write_text(sha + '  ' + archive.name + '\n')
        archives.append({'file': str(archive), 'bytes': archive.stat().st_size, 'sha256': sha,
            'files': len(included)+1})
        print(json.dumps(archives[-1]), flush=True)

    # 압축을 푼 다른 디렉터리에서도 원시 텐서 재계산과 manifest 경로가 유효한지 확인합니다.
    extraction = Path('/data/s2/minseok/rdt2-assets/share/extraction_validation_20261117')
    with ZipFile(archives[1]['file']) as archive:
        archive.extractall(extraction)
    relocated = extraction / root.name
    for line in (relocated / 'CHECKSUMS.sha256').read_text().splitlines():
        sha, relative = line.split('  ', 1)
        assert hashlib.file_digest((relocated / relative).open('rb'), 'sha256').hexdigest() == sha
    for path in (relocated / 'outputs/tenstorrent/fusion_compile').glob('*.json'):
        for kernel in json.loads(path.read_text())['kernels']:
            source = path.parent / kernel['path']
            assert source.is_file()
            assert hashlib.file_digest(source.open('rb'), 'sha256').hexdigest() == kernel['sha256']
    result = subprocess.run(['/opt/venvs/metal/bin/python3', 'recompute_metrics.py'], cwd=relocated,
        check=True, capture_output=True, text=True)
    (output_dir / 'qwen_bundle_extraction_validation.txt').write_text(result.stdout)
    (output_dir / 'qwen_bundle_archives.json').write_text(json.dumps({'archives': archives,
        'zip_integrity_verified': True, 'all_extracted_file_checksums_verified': True,
        'relocated_offline_recomputation_passed': True,
        'fresh_CPU_NPU_results_match_original_tensors': True}, indent=2))
    print('ZIP integrity, checksums, relocated kernel paths and offline recomputation: PASS')


if __name__ == '__main__':
    main()
