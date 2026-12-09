"""Estimate emitted API dispatch from actual full-task program counters.

This is not a device profiler, kernel count, FLOP count or measured utilization.
It identifies which real straight-line emitted programs need fusion/capture.
"""
import argparse
import ast
from pathlib import Path
import re

from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest


def run(identifier):
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',identifier):raise ValueError('Invalid actual TGS task ID')
    root=DATA/'decplm';directory=root/'rollouts'/identifier
    status=read_json(directory/'status.json',{});runtime=status.get('runtime',{})
    counters=runtime.get('tgs_runtime',{}).get('program_calls',{})
    if not counters or not status.get('controls'):raise ValueError('Require actual committed full-task native execution')
    programs=[]
    for name,count in counters.items():
        graph=root/f'tgs-island/native-programs/{name}/codegen/graph_0/main.py'
        if runtime.get('tgs_graphs_sha256',{}).get(name)!=digest(graph):raise ValueError('Actual runtime graph changed: '+name)
        tree=ast.parse(graph.read_text());main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_main')
        sites=sum(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name)
            and n.func.value.id=='ttnn' and n.func.attr!='deallocate' for n in ast.walk(main))
        programs.append(dict(name=name,actual_program_calls=count,emitted_api_sites=sites,
            estimated_emitted_api_invocations=count*sites,graph_sha256=digest(graph)))
    total=sum(p['estimated_emitted_api_invocations'] for p in programs)
    programs.sort(key=lambda p:p['estimated_emitted_api_invocations'],reverse=True)
    inactive=counters['prepare']-counters['writeback']
    if inactive<0:raise ValueError('Current native preparation/writeback counters are inconsistent')
    report=dict(state='recorded',source_run=identifier,recorded_at=now(),controls=status['controls'],
        physical_steps=runtime['tgs_runtime']['physical_steps'],programs=programs,
        estimated_emitted_api_invocations=total,estimated_api_invocations_per_control=total/status['controls'],
        inactive_full_manager_preparations=inactive,
        last_measured_control_wall_seconds=status['last']['policy_control_wall_seconds'],
        hardware_utilization_measured=False,actual_device_kernel_count=None,cpu_time_breakdown_measured=False,
        source_sha256=digest(__file__),
        scope='Static emitted _main TTNN call sites multiplied by actual native program counters; excludes constant setup, legacy core, policy and wrapper operations; not actual device kernel counts or a speedup benchmark',
        next_implementation_candidates=['Skip full preparation of empty narrowphase manifolds using native binary activation flags',
            'Capture or fuse the manager/prepare/joint chains while preserving persistent solver buffers and current physical equations'])
    write_json(directory/'runtime-dispatch-profile.json',report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True)
    report=run(parser.parse_args().run)
    print({k:report[k] for k in ('controls','estimated_api_invocations_per_control','inactive_full_manager_preparations')})
