"""실측 오류를 배포 휠의 빌드 커밋에 해당하는 공개 소스와 연결한다.

NPU를 실행하지 않는다. 기존 측정값은 보존하고, 소스에서 확인한 원인과
호출 경로만 확인한 부분을 구분한 별도 보고서를 생성한다.
"""
import ast
import hashlib
import json
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from decplm_mujoco.paths import OUTPUTS


DIRECTORY = OUTPUTS / 'reproduction/nn_source_mapping_20261020'
BENCHMARK = OUTPUTS / 'reproduction/stock_nn_extended_20261019'
LATEST_SITE = BENCHMARK / 'latest-venv/lib/python3.12/site-packages'
XLA_REPO = 'tenstorrent/pytorch-xla'
LATEST_XLA = 'ed8a4459ffbfad683113a362bf20a01069333801'
OLD_XLA = '56f8e61f32e1218b167ab08ab4015e2baaadf3b1'
TORCH = '70d99e998b4955e0049d13a98d77ae1b14db1f45'
PREFIX = '/artifacts/reproduction/nn_source_mapping_20261020/'


def source(repo, commit, path, marker, count):
    """고정 커밋 원본을 보존하고 함수 위치·SHA와 행번호를 함께 기록한다."""
    relative = Path('sources') / repo / commit / path
    local = DIRECTORY / relative
    raw_url = f'https://raw.githubusercontent.com/{repo}/{commit}/{path}'
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(urllib.request.urlopen(raw_url, timeout=30).read())
    raw = local.read_bytes()
    lines = raw.decode().splitlines()
    matches = [i for i, line in enumerate(lines)
               if (line == marker if marker.startswith('  - ') else marker in line)]
    assert len(matches) == 1, (path, marker, matches)
    start = matches[0]
    end = min(len(lines), start + count)
    return {'repository': repo, 'commit': commit, 'path': path,
            'line_start': start + 1, 'line_end': end,
            'github_url': f'https://github.com/{repo}/blob/{commit}/{path}#L{start+1}-L{end}',
            'raw_url': raw_url, 'snapshot_url': PREFIX + relative.as_posix(),
            'sha256': hashlib.sha256(raw).hexdigest(),
            'excerpt': '\n'.join(f'{i+1}: {lines[i]}' for i in range(start, end))}


def version_constant(path, name):
    # 패키지를 import하지 않으므로 XLA 장치 초기화나 하드웨어 점유가 없다.
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError((path, name))


def main():
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    metadata = next(LATEST_SITE.glob('pjrt_plugin_tt-*.dist-info/METADATA')).read_text()
    build = dict(re.findall(r'(tt-mlir-commit|tt-metal-commit|commit)=([0-9a-f]{40})', metadata))
    assert build['commit'] == '873c53c4ff84bd91112a1f43e788cfed75aaa914'
    assert version_constant(LATEST_SITE / 'torch_xla/version.py', '__xla_gitrev__') == LATEST_XLA
    assert version_constant(LATEST_SITE / 'torch/version.py', 'git_version') == TORCH
    assert version_constant(Path('/opt/venvs/forge/lib/python3.12/site-packages/torch_xla/version.py'), '__xla_gitrev__') == OLD_XLA
    (DIRECTORY / 'latest-pjrt-METADATA.txt').write_text(metadata)
    version_files = {'latest-torch-xla-version.py.txt': LATEST_SITE / 'torch_xla/version.py',
                     'latest-torch-version.py.txt': LATEST_SITE / 'torch/version.py',
                     'installed-torch-xla-version.py.txt': Path('/opt/venvs/forge/lib/python3.12/site-packages/torch_xla/version.py')}
    for name, path in version_files.items():
        (DIRECTORY / name).write_bytes(path.read_bytes())

    steps = {}
    for runtime, commit in [('latest', LATEST_XLA), ('installed', OLD_XLA)]:
        steps[runtime] = {
            'elu_bridge': source(XLA_REPO, commit, 'torch_xla/csrc/aten_xla_type.cpp', 'at::Tensor XLANativeFunctions::elu_backward(', 14),
            'elu_formula': source(XLA_REPO, commit, 'torch_xla/csrc/elementwise.cpp', 'xla::XlaOp BuildEluBackward(', 16),
            'selu_forward': source(XLA_REPO, commit, 'codegen/xla_native_functions.yaml', '  - selu', 1),
            'selu_autograd': source(XLA_REPO, commit, 'codegen/xla_native_functions.yaml', 'autograd:', 6),
            'pool_bridge': source(XLA_REPO, commit, 'torch_xla/csrc/aten_xla_type.cpp', 'at::Tensor XLANativeFunctions::avg_pool2d_backward(', 20),
            'pool_lowering': source(XLA_REPO, commit, 'torch_xla/csrc/pooling.cpp', 'xla::XlaOp BuildAvgPoolNdBackward(', 28),
        }
        # 두 버전 모두 저장 입력/출력 플래그가 하위 함수로 전달되지 않는지 확인한다.
        bridge = steps[runtime]['elu_bridge']['excerpt']
        assert 'bool self,' in bridge and 'bridge::GetXlaTensor(self_or_result)' in bridge
        assert 'input_scale,\n' in bridge
        assert 'output + alpha_scalar * scale_scalar' in steps[runtime]['elu_formula']['excerpt']
        assert 'selu' not in steps[runtime]['selu_autograd']['excerpt']

    reference = {
        'elu_contract': source('pytorch/pytorch', TORCH, 'tools/autograd/derivatives.yaml', '- name: elu(Tensor self,', 7),
        'celu_contract': source('pytorch/pytorch', TORCH, 'tools/autograd/derivatives.yaml', '- name: celu(Tensor self,', 3),
        'selu_contract': source('pytorch/pytorch', TORCH, 'aten/src/ATen/native/native_functions.yaml', '- func: selu(Tensor self)', 3),
        'pool_pad_ttmlir': source('tenstorrent/tt-mlir', build['tt-mlir-commit'], 'lib/Conversion/StableHLOToTTIR/StableHLOToTTIRPatterns.cpp', '      size_t current_index = 0;', 27),
        'celu_forward_hash': source(XLA_REPO, LATEST_XLA, 'torch_xla/csrc/ops/ops.cpp', 'torch::lazy::NodePtr Celu(', 13),
    }
    evidence = '/artifacts/reproduction/'
    cases = [
        {'id': 'elu', 'modules': ['ELU', 'CELU'], 'title': 'ELU · 저장 입력/출력 플래그 누락',
         'status': '코드와 실측으로 원인 확인',
         'observation': '기본 ELU, alpha=1, x=-3, 출력 기울기1: CPU 입력 기울기0.049787066876888275, NPU -2. 두 배포본에서 재현했습니다.',
         'explanation': 'PyTorch의 기본 ELU는 is_result=False와 원래 입력을 backward에 넘깁니다. XLA의 elu_backward는 이 플래그를 bool self로 받지만 하위 함수에 전달하지 않습니다. BuildEluBackward는 전달받은 텐서를 항상 순전파 출력으로 취급해 음수 구간에서 grad × input_scale × (output + alpha × scale)을 계산합니다. 기본 설정에서 입력 -3을 출력처럼 대입하면 -3+1=-2가 되어 실측과 일치합니다.',
         'remaining': 'CELU도 같은 elu_backward의 입력 저장 경로를 사용합니다. 추가 회귀 검사에서 최신1.5의 Celu 순전파 IR에 alpha 해시가 빠진 문제도 확인하고 수정했습니다. 실제 수정 전후·검증 범위는 아래 로컬 수정 카드에 표시합니다. 원본 학습 전체 검증은 아닙니다.',
         'step_ids': ['elu_bridge', 'elu_formula'], 'reference_ids': ['elu_contract', 'celu_contract', 'celu_forward_hash'],
         'evidence': [{'label': '저장 입력(False)·출력(True) 분리 실측', 'url': evidence+'stock_torch_xla_20261019/elu-arguments.json'},
                      {'label': '두 버전 고정 입력 실측 · 최신', 'url': evidence+'stock_nn_extended_20261019/latest-activation-points.json'}]},
        {'id': 'selu', 'modules': ['SELU'], 'title': 'SELU · 순전파 등록과 미분 등록의 공백',
         'status': '미분 경로 누락 확인',
         'observation': '기본 nn.SELU에서 CPU 기울기는 생성되지만 NPU 입력 기울기는 None입니다. AutogradXLA 산식을 임시 등록하면 통과하고, 등록을 해제하면 다시 누락됩니다.',
         'explanation': 'codegen/xla_native_functions.yaml의 full_codegen에는 selu가 있지만 autograd 목록에는 없습니다. 실행 dispatcher는 XLA의 RegisterXLA.cpp 커널을 선택하고 AutogradXLA에는 VariableFallbackKernel.cpp의 fallback만 남아 있습니다. 따라서 순전파 지원 목록에 있어도 미분 경로가 제공된다는 뜻은 아닙니다. 보관한 dispatcher 표와 등록 False→True→False 실험이 이 공백을 확인합니다.',
         'remaining': '목록에 selu 한 줄만 추가하면 공식 수정이 끝난다고 단정하지 않습니다. AutogradXLA 구현·등록 또는 자동 미분이 보존되는 decomposition과 회귀 검증이 필요합니다. BuildSelu 순전파 산식 자체의 오류로 판정하지 않습니다.',
         'step_ids': ['selu_forward', 'selu_autograd'], 'reference_ids': ['selu_contract'],
         'evidence': [{'label': '실제 dispatcher 등록표', 'url': evidence+'selu_autograd_20261020_v2/dispatch_before.txt'},
                      {'label': '기본·임시 등록·해제 비교 실측', 'url': evidence+'selu_autograd_20261020_v2/result.json'}]},
        {'id': 'avgpool', 'modules': ['AvgPool2d'], 'title': 'AvgPool2d · 역전파 경로와 미확정 지점',
         'status': '원인 코드 확인 · 로컬 수정 검증',
         'observation': '4×4 정수 입력, kernel=2, 출력 기울기[[1,2],[3,4]]에서 순전파는 일치합니다. 입력 기울기[0,0,0,2]는 CPU 0.5, NPU 0.75로 다릅니다. 두 배포본에서 재현했습니다.',
         'explanation': '추가 추적 결과, 최신1.5에 포함된 TT-MLIR의 StableHLOToTTIROpPadOpConversionPattern에서 current_index=0부터 좌표를 열거하는 코드를 확인했습니다. 입력값은 마지막 축이 먼저 변하는 행 우선 순서로 flatten되므로 목적지 좌표와 값이 어긋납니다. 패딩만 실행한 NPU의 정사각형·직사각형·다중 배치 결과3개가 이 기존 C++ 루프와 정확히 일치했습니다. PyTorch/XLA의 avg_pool2d_backward → BuildAvgPoolNdBackward → xla::AvgPoolGrad가 만든 내부 패딩이 이 경로를 통과합니다.',
         'remaining': '아래 TT-MLIR 원인 행은 최신1.5 휠의 빌드 커밋 기준입니다. 수정 루프123조건과 로컬 대체 lowering의 NPU 검증은 수정 카드에 공개합니다. 전체 TT-MLIR 수정 휠의 재빌드·lit 통과로 판정하지 않습니다.',
         'step_ids': ['pool_bridge', 'pool_lowering'], 'reference_ids': ['pool_pad_ttmlir'],
         'evidence': [{'label': '기존1.4 정수 예제 전체 값', 'url': evidence+'stock_nn_extended_20261019/installed-pool-points.json'},
                      {'label': '최신1.5 정수 예제 전체 값', 'url': evidence+'stock_nn_extended_20261019/latest-pool-points.json'},
                      {'label': '패딩 단독 NPU 반례3개', 'url': evidence+'nn_kernel_fixes_20261020/pad-direct-before.json'},
                      {'label': '수정 C++ 루프123조건 대조', 'url': evidence+'nn_kernel_fixes_20261020/pad-index-verification.json'}]},
    ]
    labels = {'elu_bridge': '플래그를 받지만 전달하지 않는 진입 함수', 'elu_formula': '저장 출력을 가정한 미분식',
              'selu_forward': 'full_codegen의 순전파 등록', 'selu_autograd': '별도 AutogradXLA 등록 목록',
              'pool_bridge': 'AvgPool2d 역전파 진입 함수', 'pool_lowering': 'NCHW → XLA AvgPoolGrad 호출',
              'elu_contract': 'PyTorch 기본 ELU의 저장 입력 계약', 'celu_contract': 'CELU도 같은 backward를 호출',
              'selu_contract': 'PyTorch SELU 연산 정의',
              'pool_pad_ttmlir': '최신1.5 TT-MLIR의 잘못된 내부 패딩 좌표 열거',
              'celu_forward_hash': '최신1.5 Celu 순전파 IR의 alpha 해시 누락'}
    for group in [*steps.values(), reference]:
        for key, entry in group.items():
            entry['label'] = labels[key]
    report = {'checked_at': datetime.now(timezone.utc).isoformat(),
              'scope': '검사한 배포 휠의 소스 분석입니다. upstream main이나 모든 nn 수치 차이의 원인을 판정하지 않습니다.',
              'versions': {'latest': {'label': '검사 당시 최신 공개 휠 1.5.0.dev20260831000501', 'torch_xla_commit': LATEST_XLA},
                           'installed': {'label': '기존 공개 휠 1.4.0', 'torch_xla_commit': OLD_XLA}},
              'build_commits': build, 'torch_commit': TORCH,
              'package_proofs': [{'label': '최신 휠 빌드 커밋·의존성', 'url': PREFIX+'latest-pjrt-METADATA.txt'},
                                 *[{'label': name, 'url': PREFIX+name} for name in version_files]],
              'architecture_note': 'TT-XLA 배포 스택은 PyTorch → Tenstorrent의 PyTorch/XLA 포크 → StableHLO → TT-XLA PJRT·TT-MLIR → TTNN/TT-Metal 순서로 연결됩니다. 이번 ELU와 SELU의 확인 지점은 tenstorrent/tt-xla 저장소 자체가 아니라 함께 배포된 tenstorrent/pytorch-xla 프런트엔드입니다.',
              'cases': cases, 'sources': steps, 'references': reference,
              'new_npu_execution': False, 'installed_packages_modified': False,
              'publisher_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (DIRECTORY / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({'cases': len(cases), 'source_sections': sum(map(len, steps.values()))+len(reference), 'output': str(DIRECTORY/'report.json')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
