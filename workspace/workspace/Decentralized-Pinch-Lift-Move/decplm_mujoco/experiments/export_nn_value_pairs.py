"""저장된 원시 텐서에서 같은 위치의 CPU/NPU 값을 웹용으로 추출한다.

NPU 계산을 다시 하지 않는다. 각 텐서의 최대 절대차이 위치를 고르고, 입력·
가중치 기울기 중에서도 차이가 가장 큰 텐서를 고른다. CPU/NPU의 최댓값을
각각 뽑아 서로 다른 위치의 값을 비교하지 않는다.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch


def coordinate(flat_index, shape):
    result = []
    for size in reversed(shape):
        result.append(flat_index % size)
        flat_index //= size
    return list(reversed(result))


def pair(cpu, npu, name):
    assert cpu.shape == npu.shape
    delta = (npu.double() - cpu.double()).abs()
    index = int(delta.reshape(-1).argmax())
    return {'tensor': name, 'shape': list(cpu.shape),
            'index': coordinate(index, cpu.shape), 'flat_index': index,
            'cpu': float(cpu.reshape(-1)[index]),
            'npu': float(npu.reshape(-1)[index]),
            'abs_difference': float(delta.reshape(-1)[index])}


def export_module(base, folder, name):
    raw = base / folder / name / 'tensors.pt'
    if not raw.exists():
        return {'forward_value_pair': None, 'backward_value_pair': None,
                'values_note': '실행이 완료되지 않아 이 fixture의 CPU/NPU 쌍을 저장하지 못했습니다.'}
    data = torch.load(raw, map_location='cpu', weights_only=True)
    cpu, npu = data['cpu'], data['xla']
    forward = [pair(a, b, 'output.' + str(i))
               for i, (a, b) in enumerate(zip(cpu['outputs'], npu['outputs']))]
    gradients = [pair(a, npu['gradients'][key], key) for key, a in cpu['gradients'].items()]
    assert len(cpu['outputs']) == len(npu['outputs'])
    assert cpu['gradients'].keys() == npu['gradients'].keys()
    output = {'module': name, 'runtime_folder': folder,
              'source_tensor_sha256': hashlib.sha256(raw.read_bytes()).hexdigest(),
              'outputs': [{'cpu': a.tolist(), 'npu': b.tolist()}
                          for a, b in zip(cpu['outputs'], npu['outputs'])],
              'gradients': {key: {'cpu': a.tolist(), 'npu': npu['gradients'][key].tolist()}
                            for key, a in cpu['gradients'].items()}}
    target = base / 'values' / folder / (name + '.json')
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')
    return {'forward_value_pair': max(forward, key=lambda p: p['abs_difference']),
            'backward_value_pair': max(gradients, key=lambda p: p['abs_difference']),
            'values_url': '/artifacts/reproduction/' + base.name + '/' + str(target.relative_to(base))}


def export_stock(base):
    path = base / 'summary.json'
    source = path.read_text()
    before = base / 'summary_before_value_pairs.json'
    if not before.exists():
        before.write_text(source)
    summary = json.loads(source)
    for case in summary['cases']:
        data = torch.load(base / 'default' / (case['name'] + '.pt'),
                          map_location='cpu', weights_only=True)
        forward = pair(data['cpu_output'], data['xla_output'], 'output.0')
        gradients = [pair(t, data['xla_gradients'][name], name)
                     for name, t in data['cpu_gradients'].items()]
        backward = max(gradients, key=lambda p: p['abs_difference'])
        assert abs(forward['abs_difference'] - case['forward_max_abs']) < 1e-12
        assert abs(backward['abs_difference'] - case['backward_max_abs']) < 1e-12
        case.update(forward_value_pair=forward, backward_value_pair=backward)
    summary['value_pair_scope'] = '최대 차이가 난 동일 원소의 CPU/NPU 값이며, 초기7개 구성의 기본 설정 원시 기록을 사용한다.'
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--stock-directory', type=Path)
    args = parser.parse_args()
    base = args.directory.resolve()
    summary_path = base / 'summary.json'
    source = summary_path.read_text()
    before = base / 'summary_before_value_pairs.json'
    if not before.exists():
        before.write_text(source)
    summary = json.loads(source)
    replacements = set(summary['installed_source_selection']['replaced_cases'])
    for case in summary['cases']:
        for label, folder in [('installed', 'installed_retry' if case['name'] in replacements else 'installed'),
                              ('latest', 'latest_serial')]:
            values = export_module(base, folder, case['name'])
            for stage in ['forward', 'backward']:
                p = values[stage + '_value_pair']
                if p is not None:
                    # 기존 집계와 원시 텐서가 같은 측정을 가리키는지 확인한다.
                    assert abs(p['abs_difference'] - case[label][stage + '_max_abs']) < 1e-12
            case[label].update(values)
    summary['value_pair_scope'] = '최대 차이가 난 같은 위치의 CPU/NPU 실측값. 순전파와 기울기는 각각 별도의 위치를 선택한다.'
    summary['value_export_source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    if args.stock_directory:
        export_stock(args.stock_directory.resolve())
    with (base / 'value_pairs.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['module', 'runtime', 'stage', 'tensor', 'index', 'cpu', 'npu', 'abs_difference'])
        for case in summary['cases']:
            for label in ['installed', 'latest']:
                for stage in ['forward', 'backward']:
                    p = case[label][stage + '_value_pair']
                    if p:
                        writer.writerow([case['name'], label, stage, p['tensor'], p['index'],
                                         p['cpu'], p['npu'], p['abs_difference']])
    print(json.dumps({'cases': len(summary['cases']), 'exported_cpu_npu_pairs': sum(
        c[v]['forward_value_pair'] is not None for c in summary['cases'] for v in ['installed', 'latest'])}))


if __name__ == '__main__':
    main()
