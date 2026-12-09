"""Preserve raw batch16 graphs and prepare validated exact-order optimizations."""
import copy,shutil
from pathlib import Path
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_exact_linear_graph_export import transform
from .mujoco_batch_force_only_export import prune


def main():
    root=DATA/'decplm/parameterized-core';old=root/'batch16-v1';folder=root/'batch16-opt-v2'
    if folder.exists():raise FileExistsError('Preserve prepared batch16 graphs')
    contract=read_json(old/'contract.json');assert contract['state']=='exported' and contract['batch_size']==16
    assert contract['native_adapter_sha256']==digest(ROOT/'tt_isaac/mujoco_batch16_core_export.py')
    sources={str(p):digest(p) for p in [Path(__file__),old/'contract.json',ROOT/'tt_isaac/mujoco_batch16_core_export.py',ROOT/'tt_isaac/mujoco_exact_linear_graph_export.py',ROOT/'tt_isaac/mujoco_batch_force_only_export.py',ROOT/'tt_isaac/mujoco_exact_sfpu_reduce_runtime_v2.py',ROOT/'tt_isaac/kernels/mujoco_exact_sfpu_reduce_compute_v2.cpp',ROOT/'tt_isaac/kernels/mujoco_exact_sfpu_reduce_reader.cpp',ROOT/'tt_isaac/kernels/mujoco_exact_sfpu_reduce_writer.cpp']}
    from .mujoco_g29_status import closed
    mapping=read_json(old/'input-map.json');assert mapping['passed'] and closed(mapping['sources_sha256']);sources.update(mapping['sources_sha256']);sources[str(old/'input-map.json')]=digest(old/'input-map.json')
    result=copy.deepcopy(contract);records=[]
    for info in result['stages']:
        if info.get('device_kernel'):continue
        name=info['name'];graph=old/name/'codegen/graph_0';target=folder/name/'codegen/graph_0';assert digest(graph/'main.py')==info['graph_sha256'] and info['actual_batch_size']==16
        for p in graph.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:sources[str(p)]=digest(p)
        shutil.copytree(graph,target,ignore=shutil.ignore_patterns('__pycache__'));code=(graph/'main.py').read_text();row=dict(stage=name)
        if name in ('com_pos','crb','fwd_velocity'):code,row['reductions']=transform(code)
        if name=='fwd_acceleration':
            for key in ('inputs','input_shapes','source_input_selection'):info[key]=[info[key][i] for i in mapping['input_selection']]
            row['compiled_input_selection']=mapping['input_selection']
            code,selection,stats=prune(code);row.update(input_selection=selection,statistics=stats)
            for key in ('inputs','input_shapes','source_input_selection'):info[key]=[info[key][i] for i in selection]
        (target/'main.py').write_text(code);info['graph_sha256']=digest(target/'main.py');records.append(row)
    write_json(folder/'contract.json',result)
    outputs={str(p):digest(p) for p in folder.rglob('*') if p.is_file()}
    write_json(folder/'prepare.json',dict(passed=True,sources_sha256=sources,outputs_sha256=outputs,records=records,checked_at=now(),native_verified=False));print('BATCH16_PREPARED',[(r['stage'],len(r.get('reductions',[]))) for r in records])

if __name__=='__main__':main()
