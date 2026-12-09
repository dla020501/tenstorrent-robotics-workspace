"""합산 정밀도 수정의 실제 코드·실패 과정·CPU/NPU 전후 수치를 웹에 게시한다."""
from datetime import datetime, timezone
import difflib
import hashlib
import json
from pathlib import Path
import torch

from decplm_mujoco.paths import ROOT, OUTPUTS


def main():
    directory = OUTPUTS/'reproduction/nn_reduction_fix_20261020'
    previous = OUTPUTS/'reproduction/nn_npu_revalidation_20261020T2025'
    read = lambda p: json.loads(p.read_text())
    before = read(previous/'reduction/result.json')
    after = read(directory/'reduction_after/result.json')
    adam = read(directory/'adam_after/result.json')
    old_adam = read(previous/'adam/result.json')
    axes = read(directory/'axes_after_v2/result.json')
    operators = read(directory/'operators_after/result.json')
    native = read(directory/'ttnn_axes_v2/result.json')
    options = read(directory/'fp32_options/result.json')
    assert all(r['complete'] for r in [before, after, adam, old_adam, axes, operators, native, options])
    assert adam['passed'] and axes['passed'] and len(axes['cases']) == 50
    assert operators['all_patched_gradients_passed'] and not operators['patched_forward_failures']
    patched = [c for c in operators['cases'] if c['mode'] == 'after']
    assert len(patched) == 22
    assert all(c[k]['passed'] for c in after['cases'] for k in ['mean', 'sum', 'mean_same_terms', 'sum_same_terms'])
    assert all(not c['mean']['passed'] for c in options['cases'])
    assert not after['cpu_fallback_delta']
    assert all(not c['cpu_fallback_delta'] for c in patched+adam['cases']+axes['cases'])
    kernel = ROOT/'decplm_mujoco/csrc/tt_xla_nn_fixes.cpp'
    cpp_sha = hashlib.sha256(kernel.read_bytes()).hexdigest()
    library_sha = hashlib.sha256(Path(operators['library']).read_bytes()).hexdigest()
    assert cpp_sha == operators['cpp_source_sha256'] == adam['cpp_source_sha256'] == axes['cpp_source_sha256']
    assert library_sha == operators['library_sha256'] == adam['library_sha256'] == axes['library_sha256']
    rows = []
    for b, a in zip(before['cases'], after['cases']):
        assert b['name'] == a['name']
        old = torch.load(previous/'reduction'/(b['name']+'.pt'), weights_only=True)
        new = torch.load(directory/'reduction_after'/(a['name']+'.pt'), weights_only=True)
        # 합산 방식 변경 전후에 비교하는 원소가 같은지 실제 텐서로 확인한다.
        assert torch.equal(old['cpu_terms'], new['cpu_terms'])
        assert torch.equal(old['npu_terms'], new['npu_terms'])
        rows.append(dict(name=a['name'], mean_cpu=a['mean_same_terms']['cpu'],
                         mean_before=b['mean_same_terms']['npu'], mean_after=a['mean_same_terms']['npu'],
                         mean_abs_after=a['mean_same_terms']['max_abs'],
                         sum_cpu=a['sum_same_terms']['cpu'], sum_before=b['sum_same_terms']['npu'],
                         sum_after=a['sum_same_terms']['npu'], sum_abs_after=a['sum_same_terms']['max_abs']))
    source_dir = directory/'sources'
    source_dir.mkdir(exist_ok=True)
    def artifact(path, label):
        return dict(label=label, url='/artifacts/'+str(path.relative_to(OUTPUTS)),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    sources = []
    files = [('csrc/tt_xla_nn_fixes.cpp', '실제 컴파일한 C++ · FP32 합산과 기존 nn 수정'),
             ('tt_xla_nn_fixes.py', '기본 nn 호출에 자동 등록하는 로더'),
             ('experiments/verify_nn_adam_npu.py', '동일한 Adam 10회 검사 · 허용 오차 유지'),
             ('experiments/verify_nn_reduction_npu.py', '같은 손실 원소의 sum/mean 검사'),
             ('experiments/verify_precise_reductions.py', '50개 축·길이·역전파 검사'),
             ('experiments/verify_nn_kernel_fixes.py', '기존 nn 22개 구성 회귀 검사'),
             ('experiments/probe_reduction_precision.py', 'FP32 옵션만으로 해결되지 않은 실험'),
             ('experiments/probe_ttnn_reduction_axes.py', 'TTNN 기본 합산의 별도 확인'),
             ('experiments/publish_nn_reduction_fix.py', '이 웹 게시 코드와 실측·SHA 대조')]
    for path, label in files:
        target = source_dir/(Path(path).name+'.txt')
        target.write_bytes((ROOT/'decplm_mujoco'/path).read_bytes())
        sources.append({**artifact(target, label), 'path':'decplm_mujoco/'+path})
    for name, result, script, key in [
        ('adam_after', adam, 'verify_nn_adam_npu.py', 'source_sha256'),
        ('reduction_after', after, 'verify_nn_reduction_npu.py', 'source_sha256'),
        ('axes_after_v2', axes, 'verify_precise_reductions.py', 'source_sha256'),
        ('operators_after', operators, 'verify_nn_kernel_fixes.py', 'validation_source_sha256'),
        ('fp32_options', options, 'probe_reduction_precision.py', 'source_sha256'),
        ('ttnn_axes_v2', native, 'probe_ttnn_reduction_axes.py', 'source_sha256')]:
        archived = directory/name/'source.py.txt'
        assert hashlib.sha256(archived.read_bytes()).hexdigest() == result[key]
        assert archived.read_bytes() == (ROOT/'decplm_mujoco/experiments'/script).read_bytes()
    diff = ''.join(difflib.unified_diff((directory/'kernel.before.cpp.txt').read_text().splitlines(True),
                     kernel.read_text().splitlines(True), fromfile='a/decplm_mujoco/csrc/tt_xla_nn_fixes.cpp',
                     tofile='b/decplm_mujoco/csrc/tt_xla_nn_fixes.cpp'))
    (directory/'kernel.diff.txt').write_text(diff)
    artifacts = [artifact(directory/'kernel.diff.txt', '실제 C++ 수정 diff'),
                 artifact(directory/'kernel.before.cpp.txt', '수정 전 C++'),
                 artifact(directory/'build.log', '실제 컴파일 로그')]
    for name, label in [('reduction_after','합산 수정 후'),('adam_after','Adam 수정 후'),
                        ('axes_after_v2','50개 합산 검사'),('operators_after','22개 nn 검사'),
                        ('fp32_options','실패한 FP32 옵션 실험'),('ttnn_axes_v2','기본 TTNN 합산 실험')]:
        artifacts += [artifact(directory/name/'result.json', label+' 전체 수치'),
                      artifact(directory/(name+'.log'), label+' 실행 로그')]
    regression_log = (directory/'activation-regression.log').read_text()
    assert 'Ran 4 tests' in regression_log and '\nOK\n' in regression_log
    artifacts += [artifact(directory/'activation-regression.log', '기존 회귀 검사 4개 통과 로그')]
    artifacts += [artifact(directory/'tt-metal-sum-fp32.patch', 'TT-Metal SUM 누락 수정 패치 · 재빌드 미실행')]
    for path in sorted((directory/'fp32_options/ir/irs').glob('ttnn_*.mlir')):
        artifacts.append(artifact(path, '실제 컴파일 IR · FP32 누산 옵션과 ttnn.sum'))
    for path in sorted((directory/'tt-metal-source').glob('*')):
        artifacts.append(artifact(path, '고정 TT-Metal 커밋 원문 '+path.name))
    runtime = 'outputs/tenstorrent/reproduction/stock_nn_extended_20261019/latest-venv/bin/python'
    commands = [f'PATH=/opt/venvs/metal/bin:$PATH PYTHONPATH=. {runtime} -m decplm_mujoco.tt_xla_nn_fixes']
    for module, name, extra in [('verify_nn_reduction_npu','reduction_after',''),
                               ('verify_nn_adam_npu','adam_after','--device-id 5 '),
                               ('verify_precise_reductions','axes_after_v2',''),
                               ('verify_nn_kernel_fixes','operators_after','--device-id 5 ')]:
        commands.append(f'PYTHONPATH=. {runtime} -m decplm_mujoco.experiments.{module} '
                        f'{extra}--output outputs/tenstorrent/reproduction/{directory.name}/{name}')
    data = dict(published_at=datetime.now(timezone.utc).isoformat(), validated=True,
                method='기본 sum/mean을 NPU FP32 slice_copy·add 이진 합산 트리로 lowering',
                rows=rows, adam=adam, old_adam=old_adam, axes=axes, operators=operators,
                reduction=after, native_ttnn=native, failed_options=options,
                build=dict(cpp_source_sha256=cpp_sha, library_sha256=library_sha,
                           library=operators['library'], full_upstream_rebuild=False),
                adam_max_errors={k:max(s[k]['max_abs'] for c in adam['cases'] for s in c['steps'])
                                 for k in ['loss','gradient','parameter','exp_avg','exp_avg_sq']},
                old_adam_max_loss=max(s['loss']['max_abs'] for c in old_adam['cases'] for s in c['steps']),
                sources=sources, artifacts=artifacts, commands=commands,
                process=[
                    'FP32 누산·HiFi4·근사 비활성화 옵션을 넣었지만 같은 입력의 mean/sum 차이가 남았습니다. 저장한 TTNN IR에서 f32와 fp32_dest_acc_en=true를 확인했습니다.',
                    'TTNN 직접 호출에서도 합산 차이를 재현했습니다. 고정 TT-Metal 커밋의 generic/device/reduce_op.cpp 136–143행은 정확한 FP32 경로에 AVG·MAX만 넣고 SUM을 빠뜨립니다. TT-XLA mean은 sum과 스케일 곱으로 내려와 이 영향을 받습니다. FP32 누산 옵션만 켜도 해결되지 않는 이유입니다.',
                    'TT-Metal용 별도 패치에는 SUM의 정확한 경로 선택과 row-major의 두 분기 전달을 추가했습니다. 이 네이티브 패치 전체를 재빌드·실행한 것은 아닙니다. 아래 NPU 통과 결과는 실행용 XLA C++ 수정본의 결과입니다.',
                    '실행용 C++에서 sum, sum.dim_IntList, mean, mean.dim을 FP32 이진 합산으로 등록했습니다. 기본 자동 미분·Adam은 유지하고 CPU로 계산을 옮기지 않았습니다.',
                    '축 검사 첫 스크립트의 FP64/FP32 allclose dtype 불일치를 수정했습니다. 첫 실패 기록은 axes_after에 보존하고 새 폴더 axes_after_v2에서 다시 실행했습니다.',
                    'TTNN 진단의 첫 실행은 물리 5번과 논리 장치 번호를 혼동했습니다. TT_VISIBLE_DEVICES=5 아래의 논리 0번으로 수정했습니다. 실패 로그와 수정 코드도 보존했습니다.',
                    '동일한 손실 원소·기존 허용 오차로 합산, Adam 10회, 축·길이 50개, 기존 nn 22개와 회귀 검사 4개를 다시 통과했습니다.'],
                native_patch_rebuilt=False,
                root_cause=dict(repository='tenstorrent/tt-metal', commit='d5f9bc4a43b1287523458f1af6a470c6b2adc180',
                    path='ttnn/cpp/ttnn/operations/reduction/generic/device/reduce_op.cpp',
                    line=136, function='generic::detail::reduce',
                    detail='use_sfpu_fp32_reduce가 AVG·MAX만 포함하며 SUM을 누락함. 기본 sum/mean의 f32 IR·직접 TTNN 실측과 대조.',
                    github_url='https://github.com/tenstorrent/tt-metal/blob/d5f9bc4a43b1287523458f1af6a470c6b2adc180/ttnn/cpp/ttnn/operations/reduction/generic/device/reduce_op.cpp#L136'),
                scope='검증 대상은 실제 NPU의 로컬 ATen C++ 확장입니다. TTNN 원본 sum 커널을 재빌드한 것은 아닙니다. 기본 sum/mean 호출을 정밀도를 보존하는 XLA 연산으로 바꿨습니다. 모든 입력에서 CPU와 비트 단위 일치를 보장하거나 논문 성능을 재현했다는 의미는 아닙니다.')
    (directory/'report.json').write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')
    report_path = OUTPUTS/'reproduction/nn_kernel_fixes_20261020/report.json'
    report = read(report_path)
    report.update(reduction_fix=data, published_at=data['published_at'])
    tmp = report_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    tmp.replace(report_path)
    print(json.dumps(dict(published=True, configured_nn_cases=22, reduction_cases=50,
                          adam_passed=adam['passed'], adam_max_errors=data['adam_max_errors']), ensure_ascii=False))


if __name__ == '__main__':
    main()
