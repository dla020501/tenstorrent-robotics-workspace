"""Guarded device-only patch preparation over every original shape-pair manager.

This validates the tensor backend, separately from integration into TGS. It must
wait for existing evaluation/material owners; it never preempts their device.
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
from .decplm_patch_tensor_reference import checked_tensor_reference,INPUTS,OUTPUTS,BATCH


def checked():
    directory=DATA/'decplm/tgs-contact'
    reference=checked_tensor_reference(directory)
    return directory,reference


def export():
    directory,reference=checked();target=directory/'native-program';target.mkdir(exist_ok=True)
    temporary=target/f'tmp-{os.getpid()}';temporary.mkdir(exist_ok=True)
    os.environ.update(TT_VISIBLE_DEVICES='0',JAX_PLATFORMS='tt,cpu',TMPDIR=str(temporary))
    site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
    contract=dict(state='exporting',adapter_sha256=digest(__file__),
        tensor_source_sha256=digest(Path(__file__).with_name('jax_friction_patches.py')),
        reference_sha256=digest(directory/'tensor-reference.json'),batch=BATCH,task_success=False)
    path=target/'contract.json';write_json(path,contract)
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import jax
            from tt_jax import codegen_py
            from .jax_linalg import install_tt_lowerings
            from .decplm_parameter_operators import pruned
            from .jax_friction_patches import function
            cpu=jax.devices('cpu')[0];install_tt_lowerings()
            with np.load(directory/'tensor-fixtures'/reference['behavior'][0]['file']) as a:
                examples=[a[name].copy() for name in INPUTS]
            with jax.default_device(cpu):program,selection=pruned(function(),examples)
            print('EXPORT_FULL_SCENE_PATCH_PREPARATION',BATCH,'input_selection',selection,flush=True)
            codegen_py(program,*[jax.device_put(examples[i],jax.devices('tt')[0]) for i in selection],
                compiler_options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'},
                export_path=str(target/'codegen'))
            graph=target/'codegen/graph_0/main.py'
            contract.update(state='exported',input_selection=selection,graph_sha256=digest(graph))
        except BaseException as error:
            contract.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:write_json(path,{**contract,'checked_at':now()})
    return contract


def native():
    os.environ['TT_VISIBLE_DEVICES']='0'
    directory,reference=checked();target=directory/'native-program';contract=read_json(target/'contract.json',{})
    if not (contract.get('state')=='exported' and contract.get('adapter_sha256')==digest(__file__)
            and contract.get('tensor_source_sha256')==digest(Path(__file__).with_name('jax_friction_patches.py'))
            and contract.get('reference_sha256')==digest(directory/'tensor-reference.json')):
        raise ValueError('Patch export/source contract changed')
    graph=target/'codegen/graph_0'
    if digest(graph/'main.py')!=contract['graph_sha256']:raise ValueError('Patch native graph changed')
    import torch,ttnn
    from .decplm_world import Program
    from .generated_runtime import device_only,RUNTIME_AUDIT_VERSION
    sys.path.insert(0,str(graph));import utils
    report=dict(state='checking',passed=False,cases=[],batch=BATCH,
        reference_sha256=contract['reference_sha256'],graph_sha256=contract['graph_sha256'],
        runtime_audit_version=RUNTIME_AUDIT_VERSION,physics_cpu_fallback=False,
        patch_task_runtime_verified=False,complete_physx_tgs_verified=False,task_success=False,
        scope='Native full original scene patch memory/preparation operators against independent C++ source fixtures; no contact impulse/TGS/task runtime credit')
    path=directory/'native.json';write_json(path,report);device=None;torch.set_num_threads(1)
    outputs_dir=directory/'native-outputs';outputs_dir.mkdir(exist_ok=True)
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            program=Program(graph,utils)
            caches={};recurrent_calls=0
            for file in reference['fixtures_sha256']:
                batch_key=None;recurrent=False
                if file.startswith('full-'):
                    _,step_text,batch_text=Path(file).stem.split('-');step=int(step_text);batch_key=int(batch_text)
                    if step in (0,4):caches.pop(batch_key,None)
                    recurrent=step not in (0,4)
                    if recurrent and batch_key not in caches:raise ValueError('Missing actual native previous patch state')
                with np.load(directory/'tensor-fixtures'/file) as a:
                    expected=[a['output.'+k].copy() for k in OUTPUTS]
                    values=[]
                    for i in contract['input_selection']:
                        key=INPUTS[i]
                        if recurrent and key in {'previous','previous_valid'}:
                            values.append(caches[batch_key][0 if key=='previous' else 1])
                        else:
                            values.append(ttnn.from_torch(torch.from_numpy(a[key].copy()),dtype=ttnn.float32,
                                layout=ttnn.ROW_MAJOR_LAYOUT,device=device))
                with device_only(utils) as reads:outputs=program(values)
                if batch_key is not None:
                    # Native buffers feed the next physical-step fixture directly.
                    # Host readbacks below are comparisons, never cache inputs.
                    caches[batch_key]=(outputs[5],outputs[2])
                    recurrent_calls+=int(recurrent)
                actual=[ttnn.to_torch(x).numpy().copy() for x in outputs]
                if len(actual)!=len(expected):raise ValueError('Patch output ABI mismatch')
                errors=[]
                for i,(got,want) in enumerate(zip(actual,expected)):
                    np.testing.assert_allclose(got,want,rtol=3e-6,atol=3e-6,err_msg=file+'/'+OUTPUTS[i])
                    if i in (1,2,3,4):np.testing.assert_array_equal(got,want,err_msg=file+'/'+OUTPUTS[i])
                    errors.append(float(np.max(np.abs(got-want))))
                np.testing.assert_array_equal(actual[0][:,:,[0,1,2,31,32,33,40]],expected[0][:,:,[0,1,2,31,32,33,40]])
                if reads:raise AssertionError('Patch preparation performed CPU tensor readback')
                entry=dict(file=file,passed=True,max_cpp_errors=errors,kernel_host_tensor_reads=len(reads),
                           previous_patch_state_from_native_output=recurrent)
                report['cases'].append(entry);write_json(path,report)
                np.savez(outputs_dir/file,**{name:value for name,value in zip(OUTPUTS,actual)})
                print('NATIVE_FULL_SCENE_PATCH_BATCH',entry,flush=True)
            if recurrent_calls!=6*((reference['manager_count']+BATCH-1)//BATCH):
                raise ValueError('Incomplete native recurrent full-scene patch coverage')
            report.update(state='checked',passed=True,native_full_scene_patch_operators_verified=True,
                full_scene_steps=8,manager_count=reference['manager_count'],pair_slots=reference['pair_slots'],
                native_recurrent_patch_calls=recurrent_calls)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            write_json(path,{**report,'checked_at':now()})
            if device is not None:ttnn.close_mesh_device(device)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['export','run']);args=parser.parse_args()
    export() if args.mode=='export' else native()
