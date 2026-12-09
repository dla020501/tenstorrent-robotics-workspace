"""수정된 기본 nn 연산과 기본 Adam의 반복 업데이트를 CPU/NPU에서 비교한다."""
import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time

import torch


def compare(cpu, npu):
    """최대 차이가 난 같은 원소의 실제 값도 함께 남긴다."""
    delta = (cpu.double() - npu.double()).abs()
    index = int(delta.flatten().argmax())
    return dict(cpu=float(cpu.flatten()[index]), npu=float(npu.flatten()[index]),
                max_abs=float(delta.max()), flat_index=index,
                passed=bool(torch.allclose(cpu, npu, atol=1e-5, rtol=1e-4)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device-id', type=int, default=5)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.update(TT_VISIBLE_DEVICES=str(args.device_id), PJRT_DEVICE='TT',
                      XLA_STABLEHLO_COMPILE='1')
    import torch_xla
    import torch_xla.debug.metrics as metrics
    from decplm_mujoco.tt_xla_nn_fixes import load, SOURCE
    torch.set_num_threads(1)
    device = torch_xla.device()
    library = load(build=False)
    report = dict(complete=False, device_id=args.device_id, device=str(device),
                  torch=torch.__version__, torch_xla=torch_xla.__version__,
                  pjrt_plugin_tt=importlib.metadata.version('pjrt-plugin-tt'),
                  optimizer='torch.optim.Adam(lr=0.001, foreach=False)', steps=10,
                  atol=1e-5, rtol=1e-4,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  cpp_source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                  library_sha256=hashlib.sha256(Path(library).read_bytes()).hexdigest(),
                  scope='단일 학습 파라미터와 nn 연산의 수치 검사. 로봇 정책 학습·논문 성능 재현 검사는 아님.', cases=[])
    (args.output/'source.py.txt').write_bytes(Path(__file__).read_bytes())
    started = time.monotonic()
    for name, module in [('ELU', torch.nn.ELU()), ('CELU', torch.nn.CELU(.2)),
                         ('SELU', torch.nn.SELU()), ('AvgPool2d', torch.nn.AvgPool2d(2))]:
        # 초기값과 목표값은 CPU에서 한 번 생성해 두 장치에 그대로 복사한다.
        initial = torch.linspace(-2., 2., 32).reshape(1, 2, 4, 4)
        target = torch.full_like(module(initial), .37)
        cpu_p = torch.nn.Parameter(initial.clone())
        npu_p = torch.nn.Parameter(initial.to(device))
        npu_module = copy.deepcopy(module).to(device)
        cpu_opt = torch.optim.Adam([cpu_p], lr=.001, foreach=False)
        npu_opt = torch.optim.Adam([npu_p], lr=.001, foreach=False)
        torch_xla.sync(wait=True)
        row = dict(name=name, transfer_exact=bool(torch.equal(initial, npu_p.detach().cpu())), steps=[])
        before = {n: metrics.counter_value(n) for n in metrics.counter_names() if n.startswith('aten::')}
        tensors = []
        for step in range(1, 11):
            cpu_opt.zero_grad(set_to_none=True)
            npu_opt.zero_grad(set_to_none=True)
            cpu_loss = (module(cpu_p) - target).square().mean()
            npu_loss = (npu_module(npu_p) - target.to(device)).square().mean()
            cpu_loss.backward()
            npu_loss.backward()
            torch_xla.sync(wait=True)
            # 아래 CPU 복사는 결과 관측용이다. 역전파·Adam에는 복사본을 사용하지 않는다.
            entry = dict(step=step, loss=compare(cpu_loss.detach(), npu_loss.detach().cpu()),
                         gradient=compare(cpu_p.grad, npu_p.grad.cpu()),
                         gradient_device=str(npu_p.grad.device))
            cpu_opt.step()
            npu_opt.step()
            torch_xla.sync(wait=True)
            raw = dict(cpu_parameter=cpu_p.detach().clone(), npu_parameter=npu_p.detach().cpu(),
                       cpu_gradient=cpu_p.grad.clone(), npu_gradient=npu_p.grad.cpu())
            entry['parameter'] = compare(raw['cpu_parameter'], raw['npu_parameter'])
            entry['state_devices'] = {k: str(v.device) for k, v in npu_opt.state[npu_p].items()}
            for state in ['exp_avg', 'exp_avg_sq']:
                raw['cpu_'+state] = cpu_opt.state[cpu_p][state].clone()
                raw['npu_'+state] = npu_opt.state[npu_p][state].cpu()
                entry[state] = compare(raw['cpu_'+state], raw['npu_'+state])
            tensors.append(raw)
            row['steps'].append(entry)
        row['cpu_fallback_delta'] = {n: metrics.counter_value(n)-before.get(n, 0)
            for n in metrics.counter_names() if n.startswith('aten::') and metrics.counter_value(n) != before.get(n, 0)}
        # Adam의 step은 기본 CPU 카운터다. 파라미터·기울기·두 모멘트는 XLA여야 한다.
        row['passed'] = (row['transfer_exact'] and not row['cpu_fallback_delta'] and
            all(all(s[k]['passed'] for k in ['loss', 'gradient', 'parameter', 'exp_avg', 'exp_avg_sq'])
                and s['gradient_device'].startswith('xla:')
                and all(s['state_devices'][k].startswith('xla:') for k in ['exp_avg', 'exp_avg_sq'])
                for s in row['steps']))
        torch.save(dict(initial=initial, target=target, steps=tensors), args.output/(name+'.pt'))
        report['cases'].append(row)
        print(json.dumps(dict(name=name, passed=row['passed'], final=row['steps'][-1],
                              cpu_fallback_delta=row['cpu_fallback_delta']), ensure_ascii=False), flush=True)
        (args.output/'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    report.update(complete=True, passed=all(c['passed'] for c in report['cases']),
                  elapsed_seconds=time.monotonic()-started)
    (args.output/'metrics.txt').write_text(metrics.metrics_report())
    (args.output/'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
