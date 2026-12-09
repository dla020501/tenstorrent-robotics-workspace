"""실제 실행 소스·명령과 실행문이 같은 한국어 주석본을 결과에 연결한다.

보관된 실행 원본을 덮어쓰지 않는다. 주석본의 AST가 원본과 같은지 확인하고,
결과에 기록된 SHA와 보관 원본의 SHA도 대조한다. 새 NPU 계산은 하지 않는다.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shlex

import torch


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def annotated_source(source):
    notes = [
        ('def make_fixtures', 'CPU에서 입력·초기 가중치·출력 기울기를 한 번 만들고 파일로 고정한다.'),
        ('torch.manual_seed(', '두 장치가 서로 다른 난수를 만들지 않도록 CPU 난수로만 데이터를 준비한다.'),
        ('def worker(', '한 연산을 독립 프로세스에서 검사한다. 여기서 장치 접근을 시작한다.'),
        ("os.environ['PJRT_DEVICE']", 'XLA의 실행 대상을 Tenstorrent PJRT 플러그인으로 지정한다. CUDA 장치는 사용하지 않는다.'),
        ('device = torch_xla.device()', 'XLA 장치를 먼저 초기화한다. 뒤의 .to(device) 연산이 이 NPU를 사용한다.'),
        ('for kind, target_device, double', '같은 모듈을 CPU FP32, CPU FP64 기준, NPU FP32 순서로 비교한다.'),
        ("module = copy.deepcopy(case['module'])", '같은 저장 가중치를 복제한다. 기본 nn 모듈을 유지하고 사용자 정의 backward는 넣지 않는다.'),
        ('inputs = tuple(map_inputs', '같은 저장 입력을 각 장치에 전송하고 미분할 입력만 requires_grad로 설정한다.'),
        ("row['transfer_exact']", '계산 전에 입력·가중치의 전송이 정확했는지 확인한다.'),
        ('output = module(*inputs)', '기본 nn 순전파를 호출한다. XLA 텐서의 연산 그래프는 TT-XLA가 처리한다.'),
        ("upstream = tuple(t.to(", 'CPU와 NPU에 동일한 출력 기울기를 넣는다. 손실 합산 방식의 차이를 추가하지 않는다.'),
        ('torch.autograd.backward(ys, upstream)', 'PyTorch 기본 자동 미분을 호출한다. 사용자 정의 backward 함수는 없다.'),
        ('torch_xla.sync(wait=True)', '지연 실행 중인 NPU 계산이 끝난 뒤 출력이나 기울기를 읽는다.'),
        ("gradient_tensors = {'input'", '입력 및 파라미터 기울기를 모은다. 미생성 기울기에서 난 기존 오류도 원본에 남아 있다.'),
        ("gradients = {name: t.detach()", '비교와 기록을 위해 완료된 기울기를 CPU로 가져온다.'),
        ("row['cpu_fallback_counter_delta']", '실제로 CPU fallback이 있었는지 별도 상태로 기록한다.'),
        ('torch.save(results,', '비교에 사용한 출력·기울기 전체를 원시 텐서 파일로 보존한다.'),
        ('cpu_y.backward(', 'CPU 기준에 고정 출력 기울기를 직접 전달한다.'),
        ('y.backward(', 'NPU 경로에도 같은 출력 기울기를 전달해 입력 기울기를 구한다.'),
        ('actual_g = ', '입력 기울기가 없으면 None으로 남긴다. 누락을 숫자0으로 바꾸지 않는다.'),
        ('with torch.library.Library', '임시 등록 경로는 기본 연산과 구분한다. 이 코드의 실행 결과/오류를 그대로 보존한다.'),
        ("library = torch.library.Library", '이 프로세스에만 적용할 XLA autograd 경로를 등록한다. 설치 파일은 수정하지 않는다.'),
        ('library._destroy()', '임시 등록을 해제해 원래 dispatcher 상태로 되돌린다.'),
    ]
    output = ['# 한국어 설명을 추가한 읽기용 코드입니다.',
              '# 실제 실행 원본은 별도 링크와 SHA256으로 확인할 수 있습니다.',
              '# 아래 실행문은 원본과 동일하며 주석만 추가했습니다.', '']
    for line in source.splitlines():
        stripped = line.lstrip()
        indent = line[:len(line) - len(stripped)]
        for prefix, explanation in notes:
            if stripped.startswith(prefix):
                output.append(indent + '# ' + explanation)
                break
        output.append(line)
    result = '\n'.join(output) + '\n'
    assert ast.dump(ast.parse(source)) == ast.dump(ast.parse(result))
    compile(result, '<한국어 주석본>', 'exec')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--selu-directory', type=Path, required=True)
    args = parser.parse_args()
    base = args.directory.resolve()
    root = Path(__file__).resolve().parents[2]
    outputs = root / 'outputs/tenstorrent'
    code_dir = base / 'execution_code'
    code_dir.mkdir(exist_ok=True)
    summary_path = base / 'summary.json'
    summary = json.loads(summary_path.read_text())
    fixture_path = base / 'fixtures.pt'
    assert sha(fixture_path) == summary['same_fixture_sha256']
    # 해시가 일치하는 직접 생성한 fixture만 읽는다. 외부 pickle을 받지 않는다.
    fixtures = {c['name']: c for c in torch.load(fixture_path, map_location='cpu', weights_only=False)}

    def url(path):
        return '/artifacts/' + str(path.relative_to(outputs))

    sources = {}

    def add_source(key, path, reported_sha=None, note=''):
        source = path.read_text()
        original_sha = sha(path)
        if reported_sha is not None:
            assert original_sha == reported_sha, (key, original_sha, reported_sha)
        target = code_dir / (key + '.ko.py.txt')
        target.write_text(annotated_source(source))
        sources[key] = {'original_url': url(path), 'original_sha256': original_sha,
                        'annotated_url': url(target), 'annotated_sha256': sha(target),
                        'ast_equal': True, 'reported_sha_matched': reported_sha is not None,
                        'note': note}

    runs = {}
    for folder in ['installed', 'installed_retry', 'latest_serial']:
        run = json.loads((base / folder / 'result.json').read_text())
        runs[folder] = run
        path = base / folder / 'source.py.txt'
        for row in run['cases']:
            assert sha(path) == row['source_sha256']
        add_source(folder, path, run['cases'][0]['source_sha256'], '52개 구성 검사에서 실행한 보관 원본')
    replaced = set(summary['installed_source_selection']['replaced_cases'])

    def input_info(value):
        if isinstance(value, torch.Tensor):
            return {'shape': list(value.shape), 'dtype': str(value.dtype)}
        return [input_info(v) for v in value]

    for case in summary['cases']:
        fixture = fixtures[case['name']]
        for label, folder in [('installed', 'installed_retry' if case['name'] in replaced else 'installed'),
                              ('latest', 'latest_serial')]:
            run = runs[folder]
            command = [run['python'], '-u', str(root / 'decplm_mujoco/experiments/audit_nn_modules.py'),
                       '--fixtures', str(fixture_path), '--output', str(base / folder),
                       '--case', case['name'], '--device-id', '5']
            replay = [run['python'], '-u', str(base / folder / 'source.py.txt'),
                      '--fixtures', str(fixture_path), '--output', '/tmp/decplm-nn-replay-' + label,
                      '--case', case['name'], '--device-id', '5']
            case[label]['execution'] = {'source_id': folder, 'command': shlex.join(command),
                                       'replay_command': shlex.join(replay),
                                       'module_repr': str(fixture['module']),
                                       'training': fixture['module'].training,
                                       'inputs': input_info(fixture['inputs']),
                                       'upstream': input_info(fixture['upstream']),
                                       'fixture_sha256': sha(fixture_path), 'fixture_url': url(fixture_path)}
    point_runs = {}
    for label in ['installed', 'latest']:
        python = runs['installed' if label == 'installed' else 'latest_serial']['python']
        point_runs[label] = {}
        for kind, filename, result_name in [
            ('activation', 'repro_nn_activation_points.py', label + '-activation-points.json'),
            ('pool', 'repro_stock_pool2d_xla.py', label + '-pool-points.json')]:
            result = json.loads((base / result_name).read_text())
            key = kind
            if key not in sources:
                add_source(key, base / (filename + '.txt'), result.get('source_sha256'),
                           '고정 입력 재현의 보관 원본' if kind == 'activation' else
                           '고정 pooling 보관 원본. 당시 실행 JSON에는 소스 SHA가 없었음.')
            command = [python, '-u', str(root / 'decplm_mujoco/experiments' / filename), '--output', str(base / result_name)]
            point_runs[label][kind] = {'source_id': key, 'command': 'TT_VISIBLE_DEVICES=5 ' + shlex.join(command)}
    selu_dir = args.selu_directory.resolve()
    selu = json.loads((selu_dir / 'result.json').read_text())
    add_source('selu_diagnosis', selu_dir / 'source.py.txt', selu['source_sha256'],
               '기본 경로·기본 연산 조합·임시 dispatcher 등록을 구분한 SELU 진단 코드')
    selu_command = [runs['latest_serial']['python'], '-u', str(root / 'decplm_mujoco/experiments/diagnose_selu_autograd_xla.py'),
                    '--device-id', '5', '--output', str(selu_dir)]
    manifest = {'sources': sources, 'point_runs': point_runs,
                'selu_run': {'source_id': 'selu_diagnosis', 'command': shlex.join(selu_command)},
                'scope': '실행 원본과 주석본을 구분한다. 주석본은 실행문 AST 동일성을 검사한 읽기용이며 새 NPU 결과를 만든 것이 아니다.'}
    (base / 'execution_sources.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    summary['execution_sources'] = manifest
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'sources': len(sources), 'cases': len(summary['cases']), 'all_annotated_ast_equal': True}))


if __name__ == '__main__':
    main()
