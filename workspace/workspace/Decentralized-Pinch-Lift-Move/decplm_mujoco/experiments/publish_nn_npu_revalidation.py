"""NPU 재검증의 통과·실패 결과와 실행 코드를 기존 웹 보고서에 함께 게시한다."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from decplm_mujoco.paths import ROOT, OUTPUTS


def main():
    directory = OUTPUTS/'reproduction/nn_npu_revalidation_20261020T2025'
    read = lambda name: json.loads((directory/name/'result.json').read_text())
    operators, adam, reduction = [read(n) for n in ['operators', 'adam', 'reduction']]
    assert all(r['complete'] for r in [operators, adam, reduction])
    after = [c for c in operators['cases'] if c['mode'] == 'after']
    assert len(after) == 22 and operators['all_patched_gradients_passed']
    assert not operators['patched_forward_failures']
    assert all(not c['cpu_fallback_delta'] for c in after + adam['cases'])
    assert not reduction['cpu_fallback_delta']
    # 손실 차이를 숨기거나 허용 오차를 바꾸지 않는다. 업데이트 항목만 따로 대조한다.
    assert not adam['passed']
    assert all(s[k]['passed'] for c in adam['cases'] for s in c['steps']
               for k in ['gradient', 'parameter', 'exp_avg', 'exp_avg_sq'])
    assert all(c['elementwise']['passed'] and not c['mean_same_terms']['passed']
               for c in reduction['cases'])
    report_path = OUTPUTS/'reproduction/nn_kernel_fixes_20261020/report.json'
    report = json.loads(report_path.read_text())
    assert operators['library_sha256'] == adam['library_sha256'] == report['build']['library_sha256']
    artifacts = []
    prefix = '/artifacts/reproduction/'+directory.name+'/'
    for name, source in [('operators', 'verify_nn_kernel_fixes.py'),
                         ('adam', 'verify_nn_adam_npu.py'),
                         ('reduction', 'verify_nn_reduction_npu.py')]:
        expected = operators['validation_source_sha256'] if name == 'operators' else read(name)['source_sha256']
        archived = directory/name/'source.py.txt'
        assert hashlib.sha256(archived.read_bytes()).hexdigest() == expected
        assert archived.read_bytes() == (ROOT/'decplm_mujoco/experiments'/source).read_bytes()
        for path, label in [(name+'/result.json', name+' 전체 수치'),
                            (name+'/source.py.txt', name+' 실제 코드·한국어 주석'),
                            (name+'.log', name+' 실제 로그')]:
            artifacts.append(dict(label=label, url=prefix+path))
    runtime = 'outputs/tenstorrent/reproduction/stock_nn_extended_20261019/latest-venv/bin/python'
    commands = [f'TT_VISIBLE_DEVICES=5 PYTHONPATH=. {runtime} -m decplm_mujoco.experiments.{module} '
                f'{"--device-id 5 " if name != "reduction" else ""}--output '
                f'outputs/tenstorrent/reproduction/{directory.name}/{name}'
                for name, module in [('operators', 'verify_nn_kernel_fixes'),
                                     ('adam', 'verify_nn_adam_npu'), ('reduction', 'verify_nn_reduction_npu')]]
    fresh = dict(executed_at=datetime.fromtimestamp((directory/'reduction/result.json').stat().st_mtime, timezone.utc).isoformat(),
                 architecture='Blackhole', pci_device=Path('/sys/class/tenstorrent/tenstorrent!5/device').resolve().name,
                 operators=operators, adam=adam, reduction=reduction,
                 operator_max_forward=max(c['forward']['max_abs'] for c in after),
                 operator_max_gradient=max(c['gradient']['max_abs'] for c in after),
                 conclusion='손실 원소를 NPU에서 CPU로 복사해 같은 원소를 합산해도 NPU mean/sum과 차이가 납니다. '
                 '예: SELU 손실 원소의 CPU mean 1.501051664352417, NPU mean 1.498046875. '
                 '원소별 계산은 통과했지만 합산 단계에 오차가 남아 있습니다. 정밀도를 낮추는 정확한 내부 위치는 아직 확인하지 않았습니다.',
                 scope='로컬 C++ XLA 확장으로 실제 NPU 실행. 전체 PyTorch/XLA·TT-MLIR 재빌드, 로봇 정책 장기 학습, 논문 성능 재현은 이 검사의 범위에 포함되지 않습니다.',
                 artifacts=artifacts, commands=commands)
    (directory/'report.json').write_text(json.dumps(fresh, ensure_ascii=False, indent=2)+'\n')
    # 기존 22개·원래 fixture·패치 자료는 유지하고 새 실행 증거만 추가한다.
    report.update(revalidation=fresh, published_at=datetime.now(timezone.utc).isoformat())
    tmp = report_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    tmp.replace(report_path)
    print(json.dumps(dict(published=True, operators=len(after), adam_overall_passed=adam['passed'],
                          update_metrics_passed=True, remaining_issue='mean/sum loss reduction'), ensure_ascii=False))


if __name__ == '__main__':
    main()
