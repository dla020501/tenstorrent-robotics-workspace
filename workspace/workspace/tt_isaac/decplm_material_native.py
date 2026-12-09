"""Guarded native full-scene material combination and TGS pair projection.

These operators do not replace the live task's single-coefficient contact law.
Full friction-patch preparation, persistent anchors and coupled TGS integration
remain separate requirements before a material-randomized task can be claimed.
"""
import argparse
import fcntl
import os
from pathlib import Path
import site
import sys

import numpy as np

from .storage import DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .decplm_material_reference import source_hashes
from .jax_materials import POLICY


def checked_reference():
    root=DATA/'decplm';directory=root/'materials';reference=read_json(directory/'reference.json',{})
    if not (reference.get('passed') and reference.get('policy')==POLICY and len(reference.get('cases',[]))==5
            and len(reference.get('projection_cases',[]))==1 and reference.get('sampler',{}).get('passed')
            and reference.get('source_sha256')==source_hashes()
            and reference.get('model_sha256')==digest(root/'scene-mjx.mjb')
            and reference.get('contact_layout_sha256')==digest(root/'runtime/schema.json')
            and reference.get('compact_layout_sha256')==digest(root/'compact/contract.json')
            and reference.get('initial_layout_sha256')==digest(root/'runtime/initial.npz')
            and reference.get('projection_scale_source_sha256')==digest(root/'interval-wrenches/connected/step-0.npz')
            and reference.get('fixtures_sha256')):
        raise ValueError('Full material operators require current original-source sampler and independent C++/CPU gates')
    for name,sha in reference['fixtures_sha256'].items():
        if Path(name).name!=name or digest(directory/name)!=sha:raise ValueError('Material fixture changed: '+name)
    return root,directory,reference


def functions(root,directory):
    import jax.numpy as jp
    from .jax_materials import pair_coefficients,friction_pair
    with np.load(directory/'pair-layout.npz') as a:pairs=a['pairs'].copy()
    selected=read_json(root/'compact/contract.json')['groups']
    groups=[g for g in read_json(root/'runtime/schema.json')['groups'] if g['id'] in selected]
    def combine(properties,modes):
        full=pair_coefficients(properties,modes,jp.asarray(pairs))
        compact=jp.concatenate([full[g['contact_start']:g['contact_stop']] for g in groups],axis=0)
        return full,compact
    return {'combine':combine,'project':friction_pair}


def export():
    root,directory,reference=checked_reference();target=directory/'native-programs';target.mkdir(exist_ok=True)
    temporary=target/f'tmp-{os.getpid()}';temporary.mkdir(exist_ok=True)
    os.environ.update(TT_VISIBLE_DEVICES='0',JAX_PLATFORMS='tt,cpu',TMPDIR=str(temporary))
    site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
    contract={'state':'exporting','policy':POLICY,'programs':{},'task_success':False,
        'reference_sha256':digest(directory/'reference.json'),'adapter_sha256':digest(__file__)}
    path=target/'contract.json';write_json(path,contract)
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import jax
            from tt_jax import codegen_py
            from .jax_linalg import install_tt_lowerings
            from .decplm_parameter_operators import pruned
            cpu=jax.devices('cpu')[0];install_tt_lowerings()
            with np.load(directory/reference['cases'][0]['file']) as a:combine=[a['properties'].copy(),a['modes'].copy()]
            with np.load(directory/reference['projection_cases'][0]['file']) as a:project=[a[str(i)].copy() for i in range(6)]
            examples={'combine':combine,'project':project}
            for name,function in functions(root,directory).items():
                with jax.default_device(cpu):program,selection=pruned(function,examples[name])
                values=[examples[name][i] for i in selection]
                print('EXPORT_FULL_MATERIAL_OPERATOR',name,'input_selection',selection,flush=True)
                codegen_py(program,*[jax.device_put(v,jax.devices('tt')[0]) for v in values],
                    compiler_options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'},
                    export_path=str(target/name/'codegen'))
                graph=target/name/'codegen/graph_0/main.py'
                contract['programs'][name]={'input_selection':selection,'graph_sha256':digest(graph)};write_json(path,contract)
            contract['state']='exported'
        except BaseException as error:
            contract.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:write_json(path,{**contract,'checked_at':now()})
    return contract


def native():
    os.environ['TT_VISIBLE_DEVICES']='0'
    root,directory,reference=checked_reference();target=directory/'native-programs';contract=read_json(target/'contract.json',{})
    if not (contract.get('state')=='exported' and contract.get('policy')==POLICY
            and contract.get('reference_sha256')==digest(directory/'reference.json')
            and contract.get('adapter_sha256')==digest(__file__)):
        raise ValueError('Material native source/ABI contract changed')
    import torch,ttnn
    from .decplm_world import Program
    from .generated_runtime import device_only,RUNTIME_AUDIT_VERSION
    sys.path.insert(0,str(target/'combine/codegen/graph_0'));import utils
    report={'state':'checking','passed':False,'policy':POLICY,'cases':[],'projection_cases':[],
        'reference_sha256':contract['reference_sha256'],'graphs_sha256':{},'runtime_audit_version':RUNTIME_AUDIT_VERSION,
        'physics_cpu_fallback':False,'task_success':False,'original_domain_randomization_verified':False,
        'material_task_runtime_verified':False,'complete_physx_tgs_verified':False}
    path=directory/'native.json';write_json(path,report);device=None;torch.set_num_threads(1)
    output_directory=directory/'native-outputs';output_directory.mkdir(exist_ok=True)
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            programs={}
            for name,info in contract['programs'].items():
                graph=target/name/'codegen/graph_0'
                if digest(graph/'main.py')!=info['graph_sha256']:raise ValueError('Material graph changed: '+name)
                programs[name]=Program(graph,utils);report['graphs_sha256'][name]=info['graph_sha256']
            def upload(v):return ttnn.from_torch(torch.from_numpy(np.asarray(v,dtype='float32').copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            def call(name,values):return programs[name]([values[i] for i in contract['programs'][name]['input_selection']])
            for case in reference['cases']:
                with np.load(directory/case['file']) as a:
                    values=[upload(a[key]) for key in ('properties','modes')]
                    expected=[a[key].copy() for key in ('full_reference','compact_reference')]
                with device_only(utils) as reads:outputs=call('combine',values)
                actual=[ttnn.to_torch(v).numpy().copy() for v in outputs]
                errors=[]
                for got,want in zip(actual,expected):
                    np.testing.assert_allclose(got,want,rtol=1e-5,atol=1e-5);errors.append(float(abs(got-want).max()))
                if reads:raise AssertionError('Material combination performed CPU tensor readback')
                entry={'case':case['case'],'passed':True,'max_cpp_errors':errors,'kernel_host_tensor_reads':len(reads)}
                report['cases'].append(entry);write_json(path,report);print('NATIVE_FULL_SCENE_MATERIALS',entry,flush=True)
                np.savez(output_directory/case['file'],full=actual[0],compact=actual[1])
            for case in reference['projection_cases']:
                with np.load(directory/case['file']) as a:
                    values=[upload(a[str(i)]) for i in range(6)];expected=[a['output.'+str(i)].copy() for i in range(3)]
                with device_only(utils) as reads:outputs=call('project',values)
                actual=[ttnn.to_torch(v).numpy().copy() for v in outputs]
                for got,want in zip(actual,expected):np.testing.assert_allclose(got,want,rtol=1e-5,atol=1e-5)
                np.testing.assert_array_equal(actual[1],expected[1])
                if reads:raise AssertionError('Static/dynamic friction-pair projection performed CPU tensor readback')
                entry={'file':case['file'],'pairs':case['pairs'],'passed':True,'kernel_host_tensor_reads':len(reads)}
                report['projection_cases'].append(entry);write_json(path,report);print('NATIVE_SOURCE_TGS_PAIR_PROJECTION',entry,flush=True)
                np.savez(output_directory/case['file'],**{str(i):v for i,v in enumerate(actual)})
            report.update(state='checked',passed=True,native_material_and_projection_operators_verified=True)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            write_json(path,{**report,'checked_at':now()})
            if device is not None:ttnn.close_mesh_device(device)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['export','run']);args=parser.parse_args()
    export() if args.mode=='export' else native()
