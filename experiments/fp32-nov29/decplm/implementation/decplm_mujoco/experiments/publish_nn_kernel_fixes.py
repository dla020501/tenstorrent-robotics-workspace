"""수정 소스·실행 코드·실측 검증과 실패한 중간 시도를 웹 자료로 보존한다."""
import difflib
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
from datetime import datetime, timezone

import torch

from decplm_mujoco.paths import ROOT, OUTPUTS
from decplm_mujoco.experiments.export_nn_value_pairs import export_module


DIRECTORY = OUTPUTS/'reproduction/nn_kernel_fixes_20261020'
PREFIX = '/artifacts/reproduction/nn_kernel_fixes_20261020/'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def freeze(relative, data):
    target = DIRECTORY/relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return {'url': PREFIX+relative, 'sha256': sha(data)}


def upstream_changes(name, explanations):
    checkout = DIRECTORY/'upstream'/name
    commit = subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip()
    files = subprocess.check_output(['git', '-C', str(checkout), 'diff', '--name-only', 'HEAD'], text=True).splitlines()
    untracked = subprocess.check_output(['git', '-C', str(checkout), 'ls-files', '--others', '--exclude-standard'], text=True).splitlines()
    rows = []
    patches = []
    for relative in [*files, *untracked]:
        result = subprocess.run(['git', '-C', str(checkout), 'show', 'HEAD:'+relative], capture_output=True)
        before = result.stdout if result.returncode == 0 else b''
        after = (checkout/relative).read_bytes()
        difference = ''.join(difflib.unified_diff(before.decode().splitlines(True), after.decode().splitlines(True),
                    fromfile='a/'+relative if before else '/dev/null', tofile='b/'+relative))
        patches.append('diff --git a/'+relative+' b/'+relative+'\n'+difference)
        stem = 'review/'+name+'/'+relative
        rows.append({'repository': 'tenstorrent/'+name, 'commit': commit, 'path': relative,
                     'explanation': explanations[relative], 'added': not before,
                     'before': freeze(stem+'.before.txt', before),
                     'after': freeze(stem+'.after.txt', after),
                     'diff': freeze(stem+'.diff.txt', difference.encode()),
                     'github_url': f'https://github.com/tenstorrent/{name}/blob/{commit}/{relative}' if before else None})
    patch = freeze(name+'.patch', ''.join(patches).encode())
    return rows, patch


def main():
    validation = json.loads((DIRECTORY/'verification_final_celu_hash/result.json').read_text())
    assert validation['complete'] and validation['all_patched_gradients_passed']
    assert not validation['patched_forward_failures']
    assert all(r['transfer_exact'] and r['gradient_device'].startswith('xla') for r in validation['cases'] if r['mode'] == 'after')
    assert sha((ROOT/'decplm_mujoco/csrc/tt_xla_nn_fixes.cpp').read_bytes()) == validation['cpp_source_sha256']
    assert sha((ROOT/'decplm_mujoco/experiments/verify_nn_kernel_fixes.py').read_bytes()) == validation['validation_source_sha256']
    assert sha(Path(validation['library']).read_bytes()) == validation['library_sha256']
    frozen = json.loads((DIRECTORY/'frozen_4_celu_hash/result.json').read_text())
    original = json.loads((OUTPUTS/'reproduction/stock_nn_extended_20261019/summary.json').read_text())
    original_raw = json.loads((OUTPUTS/'reproduction/stock_nn_extended_20261019/latest_serial/result.json').read_text())
    assert frozen['complete'] and len(frozen['cases']) == 4
    assert frozen['fixture_sha256'] == original['same_fixture_sha256']
    assert all(c['status'] == 'matched' and not c['cpu_fallback_counter_delta'] for c in frozen['cases'])
    original_audit = OUTPUTS/'reproduction/stock_nn_extended_20261019/latest_serial/source.py.txt'
    assert all(c['source_sha256'] == sha(original_audit.read_bytes()) for c in frozen['cases'])
    regression = (DIRECTORY/'activation-regression.log').read_text()
    assert 'Ran 4 tests' in regression and '\nOK\n' in regression

    reasons = {
        'codegen/xla_native_functions.yaml': '순전파 전용 selu 등록을 제거해 기본 CompositeImplicitAutograd의 ELU 분해가 유지되게 합니다.',
        'torch_xla/csrc/aten_xla_type.cpp': '저장 입력/출력 구분 플래그 is_result를 버리지 않고 하위 함수에 전달합니다.',
        'torch_xla/csrc/elementwise.cpp': 'is_result=False에서는 exp(input*input_scale) 미분을 쓰고, True에서는 기존 출력 기준 미분식을 씁니다. 양수 입력의 선택되지 않는 exp 오버플로도 피합니다.',
        'torch_xla/csrc/elementwise.h': '미분식 생성 함수의 선언에 is_result를 추가합니다.',
        'torch_xla/csrc/ops/ops.cpp': '플래그를 lowering에 전달하고 alpha·scale·input_scale·플래그를 IR 캐시 해시에 포함합니다. Celu 순전파 IR에도 누락된 alpha 해시를 추가합니다.',
        'torch_xla/csrc/ops/ops.h': 'IR 생성 함수 선언에 플래그를 추가합니다.',
        'torch_xla/csrc/tensor_methods.cpp': 'XLA 텐서에서 IR 생성으로 플래그를 전달합니다.',
        'torch_xla/csrc/tensor_methods.h': '해당 텐서 함수 선언과 구현의 인자를 맞춥니다.',
        'test/test_nn_activation_gradients.py': '비단위 계수·inplace ELU·CELU·SELU·저장 입력/출력 ATen 경로를 CPU와 대조하는 회귀 검사를 추가합니다.',
        'lib/Conversion/StableHLOToTTIR/StableHLOToTTIRPatterns.cpp': '내부 패딩 목적지 좌표를 마지막 축부터 증가시켜, 행 우선으로 펼친 입력값의 순서와 맞춥니다.',
        'test/ttmlir/Conversion/StableHLOToTTIR/pad_interior_row_major.mlir': '2×2와2×3 입력의 올바른 scatter 인덱스를 검사하는 MLIR 회귀 예제를 추가합니다. 전체 lit 실행은 미실행입니다.',
    }
    changes, patches = [], []
    for name in ['pytorch-xla', 'tt-mlir']:
        rows, patch = upstream_changes(name, reasons)
        changes.extend(rows)
        patches.append({'label': name+' 수정 패치', **patch})

    executed = []
    for relative, label in [
        ('decplm_mujoco/csrc/tt_xla_nn_fixes.cpp', '실제 컴파일한 로컬 C++ 커널 · 한국어 주석'),
        ('decplm_mujoco/tt_xla_nn_fixes.py', '버전 확인·C++ 로드·별도 환경 자동 등록'),
        ('decplm_mujoco/experiments/verify_nn_kernel_fixes.py', '22개 구성의 CPU·NPU 수정 전후 검증 코드'),
        ('decplm_mujoco/experiments/verify_pad_index_patch.py', '수정 C++ 루프의 추출 컴파일·123조건 대조 코드'),
        ('decplm_mujoco/experiments/publish_nn_kernel_fixes.py', '이 웹 자료 생성 코드'),
    ]:
        executed.append({'label': label, 'path': relative, **freeze('executed_sources/'+Path(relative).name+'.txt', (ROOT/relative).read_bytes())})
    for path, label in [
        (original_audit, '기존4개 fixture를 그대로 실행한 원본 검사 코드'),
        (DIRECTORY/'upstream/pytorch-xla/test/test_nn_activation_gradients.py', '실제로 통과한 회귀 검사4개 코드'),
        (DIRECTORY/'patched-venv/lib/python3.12/site-packages/zz_decplm_nn_fixes.pth', '별도 환경에서 사용한 자동 등록 .pth'),
    ]:
        executed.append({'label': label, 'path': str(path.relative_to(ROOT)),
                         **freeze('executed_sources/'+path.name+'.txt', path.read_bytes())})
    # 처음 실패한 진단도 보존한다. 결과가 나온 실행 코드의 보관본을 덮어쓰지 않는다.
    for name in ['decplm_pool_hlo_probe.py', 'decplm_probe_pad_direct.py', 'decplm_data_movement_probe.py',
                 'decplm_data_movement_probe_v2.py', 'decplm_pool_stages.py', 'decplm_pool_barrier.py',
                 'decplm_nn_patch_smoke.py', 'decplm_patch_upstream.py']:
        source = Path('/tmp')/name
        if source.exists():
            freeze('diagnostic_sources/'+name+'.txt', source.read_bytes())

    points = []
    for name in ['ELU', 'CELU', 'SELU', 'AvgPool2d']:
        fixture = name+'_points' if name != 'AvgPool2d' else name+'_integer'
        before = next(r for r in validation['cases'] if r['mode'] == 'before' and r['name'] == fixture)
        after = next(r for r in validation['cases'] if r['mode'] == 'after' and r['name'] == fixture)
        index = (0, 2) if name != 'AvgPool2d' else (0, 0, 0, 2)
        def at(value):
            if value is None:
                return None
            for i in index:
                value = value[i]
            return value
        points.append({'name': name, 'coordinate': list(index), 'input': -3 if name != 'AvgPool2d' else 2,
                       'cpu': at(after['cpu_gradient']), 'npu_before': at(before['npu_gradient']),
                       'npu_after': at(after['npu_gradient'])})
    frozen_rows = []
    for row in frozen['cases']:
        old = next(c for c in original_raw['cases'] if c['name'] == row['name'])
        for field in ['input_sha256', 'initial_state_sha256', 'upstream_sha256']:
            assert row[field] == old[field], (row['name'], field)
        frozen_rows.append({**row, **export_module(DIRECTORY, 'frozen_4_celu_hash', row['name'])})
    steps = [
        {'title': 'ELU/CELU · 저장 텐서 계약 수정', 'detail': 'is_result를 끝까지 전달하고 입력 저장·출력 저장의 미분식을 분리했습니다. 계수와 플래그도 IR 캐시 해시에 포함했습니다.'},
        {'title': 'SELU · 합성 자동 미분 복구', 'detail': 'upstream 패치에서는 순전파 전용 등록을 제거했습니다. 실행용 C++ 확장은 AutogradXLA에서 기본 ELU를 호출해 기본 자동 미분과 수정한 XLA backward를 사용합니다.'},
        {'title': 'AvgPool2d · 내부 패딩 순서 오류 규명', 'detail': '패딩만 실행한 NPU 결과3개가 기존 C++ 루프의 잘못된 좌표와 일치했습니다. 마지막 축부터 증가하도록 수정한 실제 루프를 추출·컴파일해123조건에서 독립 기준과 대조했습니다.'},
        {'title': '첫 로컬 수정본의 추가 차이 추적', 'detail': 'v1·v2에서는 패딩·ceil·분모 변경 조건에 추가 차이가 남았습니다. 최적화 장벽만으로는 해결되지 않았고, 전체 sync 시도는 반환 layout 불일치 오류도 냈습니다. 실패 기록을 보존했습니다.'},
        {'title': '로컬 C++ 뷰 처리 수정', 'detail': 'backend 내부의 slice·flatten 뷰 경로를 slice_copy·view_copy로 교체하자 추가 차이가 사라졌습니다. 임시 동기화·Python 호출은 최종 C++ 코드에서 제거했습니다. 이 부분은 제 첫 수정본의 문제로 구분합니다.'},
        {'title': 'CELU 계수 변경 회귀 검사에서 캐시 오류 추가 발견', 'detail': '초기22개 구성은 통과했지만 같은 입력을 재사용해 alpha를 .2→1→2로 바꾸는 검사에서 이전 계수의 순전파가 재사용됐습니다. Celu IR의 alpha 해시 누락을 수정하고 로컬 커널도 계수를 해시하는 기본 ELU 경로로 교체했습니다. 실패 로그도 보존했습니다.'},
        {'title': '수정본 자동 적용과 원래 검사 재실행', 'detail': '별도 patched-venv의 고유 .pth에서 C++ 수정을 자동 등록합니다. 처음 sitecustomize 방식은 시스템 모듈에 가려져 .pth 방식으로 수정했습니다. 저장된 원래4개 fixture와 원본 검사 코드를 그대로 실행했습니다.'},
    ]
    python = DIRECTORY/'patched-venv/bin/python'
    latest_python = OUTPUTS/'reproduction/stock_nn_extended_20261019/latest-venv/bin/python'
    commands = [
        {'label': 'C++ 수정본 컴파일', 'command': 'PATH=/opt/venvs/metal/bin:$PATH '+shlex.quote(str(latest_python))+' -m decplm_mujoco.tt_xla_nn_fixes'},
        {'label': '22개 구성의 수정 전후 검사', 'command': shlex.quote(str(latest_python))+' -m decplm_mujoco.experiments.verify_nn_kernel_fixes --device-id 5 --output '+shlex.quote(str(DIRECTORY/'verification_final_celu_hash'))},
        {'label': '저장된 원래4개 fixture 재검사', 'command': 'TT_VISIBLE_DEVICES=5 '+shlex.quote(str(python))+' '+shlex.quote(str(original_audit))+' --fixtures '+shlex.quote(str(OUTPUTS/'reproduction/stock_nn_extended_20261019/fixtures.pt'))+' --output '+shlex.quote(str(DIRECTORY/'frozen_4_celu_hash'))+' --only ELU CELU SELU AvgPool2d --timeout 180'},
        {'label': '계수·inplace·저장 텐서 회귀 검사', 'command': 'TT_VISIBLE_DEVICES=5 '+shlex.quote(str(python))+' '+shlex.quote(str(DIRECTORY/'upstream/pytorch-xla/test/test_nn_activation_gradients.py'))},
        {'label': '수정한 C++ 패딩 좌표 루프123조건 검사', 'command': shlex.quote(str(ROOT/'.venv-tt/bin/python'))+' -m decplm_mujoco.experiments.verify_pad_index_patch'},
    ]
    report = {'published_at': datetime.now(timezone.utc).isoformat(), 'validated': True,
              'scope': '로컬 수정본의 합성 FP32 수치 검증입니다. 전체 PyTorch/XLA·TT-MLIR 수정 휠 재빌드나 논문 성능 재현을 뜻하지 않습니다.',
              'build': {'local_cpp_extension_compiled': True, 'full_upstream_rebuild': False,
                        'library': validation['library'], 'library_sha256': validation['library_sha256'],
                        'cpp_source_sha256': validation['cpp_source_sha256'], 'python': str(python)},
              'runtime_command': 'TT_VISIBLE_DEVICES=5 '+shlex.quote(str(python))+' your_script.py',
              'original_audit_command': 'TT_VISIBLE_DEVICES=5 '+shlex.quote(str(python))+' '+shlex.quote(str(OUTPUTS/'reproduction/stock_nn_extended_20261019/latest_serial/source.py.txt'))+' --fixtures '+shlex.quote(str(OUTPUTS/'reproduction/stock_nn_extended_20261019/fixtures.pt'))+' --output /tmp/decplm_nn_fixed_new --only ELU CELU SELU AvgPool2d',
              'points': points, 'validation': validation, 'frozen_cases': frozen_rows,
              'activation_regression': {'tests': 4, 'passed': True, 'log_url': PREFIX+'activation-regression.log'},
              'pad_index_validation': json.loads((DIRECTORY/'pad-index-verification.json').read_text()),
              'changes': changes, 'patches': patches, 'executed_sources': executed, 'execution_commands': commands, 'process': steps,
              'remaining': ['전체 스택 재빌드·원본 MLIR lit 검사는 미실행입니다. 실제 NPU 검사 대상은 컴파일한 로컬 ATen C++ 확장입니다.',
                            '검사 범위는 FP32·고정 입력과22개 구성 및 저장된4개 fixture입니다. 모든 dtype·inplace 변형·입력에 대한 보장은 아닙니다.',
                            '원래52개 배포본 결과는 수정 전 기록으로 보존합니다. 다른 연산의 수치 차이와 논문 학습 성능은 해결한 것으로 판정하지 않습니다.',
                            'AvgPool2d 대체 lowering의 처리량·장시간 학습 성능은 측정하지 않았습니다.']}
    (DIRECTORY/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    shutil.copyfile(DIRECTORY/'verification_final_celu_hash/source.py.txt', DIRECTORY/'executed_sources/verify_nn_kernel_fixes.executed.py.txt')
    print(json.dumps({'validated': True, 'upstream_files': len(changes), 'patched_configurations': len([r for r in validation['cases'] if r['mode']=='after']), 'frozen_cases': len(frozen_rows)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
