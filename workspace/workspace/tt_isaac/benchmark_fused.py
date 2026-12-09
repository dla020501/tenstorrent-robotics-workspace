"""Matched prismatic benchmark with both spatial and temporal kernel fusion."""
import fcntl

from .benchmark_optimized import measure, measure_cpu
from .storage import DATA, now, write_json, device_lock_path


def main():
    report = {'passed':False,'state':'running','cases':[],'cpu_control':[], 'checked_at':now(),
              'steps_per_trial':1920,'warmup_steps':60,'npu_trials':5,
              'scope':'Same 1920 steps, 60 warmup, 5 warm NPU trials per method/size; median including host submission and final synchronize. Initial state checked; final state checked after each trial. Compile/capture/upload/snapshots/CPU validation/USD/web/native callbacks excluded. CPU control: 9 trials without device open.',
              'limits':['Blackhole chip 0, prismatic model only','CPU reference is FP64, NPU FP32',
                        'One-step fused preserves native per-step callback opportunities; six-step fused assumes fixed parameters and no intermediate callbacks.',
                        'Not a GPU comparison or pure arithmetic timing; host load affects wall time.']}
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            for n in (1024,8192):
                cases = [measure('prismatic',n,method,steps=1920,trials=5,warmup=60) for method in
                         ('eager','reuse','trace_single','trace_batch','fused_single','fused_batch')]
                cpu = measure_cpu('prismatic',n,steps=1920,warmup=60)
                report['cpu_control'].append(cpu)
                trace = next(c for c in cases if c['method']=='trace_batch')['median_npu_seconds']
                for case in cases:
                    case.update(cpu_control_seconds=cpu['median_seconds'],
                                speedup_over_eager=cases[0]['median_npu_seconds']/case['median_npu_seconds'],
                                speedup_over_trace=trace/case['median_npu_seconds'],
                                npu_time_over_cpu_control=case['median_npu_seconds']/cpu['median_seconds'])
                report['cases'].extend(cases)
                write_json(DATA/'fused-benchmark.json',report)
            report.update(passed=True,state='passed')
        except BaseException as exc:
            report.update(state='failed',error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            report['checked_at']=now()
            write_json(DATA/'fused-benchmark.json',report)


if __name__=='__main__':
    main()
