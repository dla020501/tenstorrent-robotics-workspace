"""Export/physically validate all original constraint rows, without filtering."""
import argparse
import fcntl
import os
from pathlib import Path
import site
import sys
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_allrows_solver_v2 import directory as reference_directory,sources as reference_sources


def directory():return DATA/'decplm/mujoco-adaptive/allrows-solver-device-v1'


def checked_reference():
    folder=reference_directory();r=read_json(folder/'reference.json',{})
    if not r.get('passed') or not r.get('all_original_rows_preserved') or r.get('constraint_rows')!=37521 or r.get('contact_slots')!=12495 \
            or len(r.get('groups',[]))!=185 or len(r.get('cases',[]))!=33 or not all(c.get('passed') for c in r['cases']) \
            or r.get('sources_sha256')!=reference_sources() or not closed(r.get('recorded_sources_sha256')) \
            or not closed({str(folder/n):sha for n,sha in r.get('fixtures_sha256',{}).items()}):
        raise ValueError('Complete current original185-group/37521-row CPU reference required')
    return folder,r


def sources():
    folder,r=checked_reference()
    from . import jax_mjx_compat,jax_linalg
    paths=[Path(__file__),Path(jax_mjx_compat.__file__),Path(jax_linalg.__file__),folder/'reference.json',folder/'contract.json']
    return {**r['sources_sha256'],**{str(p):digest(p) for p in paths}}


def build():
    import jax
    import jax.numpy as jp
    import mujoco
    from mujoco import mjx
    from .decplm_broadphase import metadata
    from .mujoco_cbox_layout import expand_state
    from .mujoco_allrows_solver_v2 import programs
    folder,r=checked_reference();schema=read_json(DATA/'decplm/runtime/schema.json');c=read_json(folder/'contract.json')
    model_c=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));model=mjx.put_model(model_c);state=mjx.make_data(model_c)
    contacts,_,_=metadata(model,state);full,_,_=expand_state(state.replace(contact=contacts),schema)
    make,newton,live,outputs=programs(model,full,schema)
    if live!=c['input_leaves'] or list(outputs)!=c['outputs']:raise ValueError('Full-row live dependencies changed')
    with np.load(folder/'case-0-constraint-inputs.npz') as a:constraints=[jp.asarray(a[str(i)]) for i in live]
    with np.load(folder/'case-0-newton-inputs.npz') as a:values=[jp.asarray(a[str(i)]) for i in range(8)]
    return dict(constraints=(make,constraints),newton=(newton,values))


def export():
    os.environ.update(TT_VISIBLE_DEVICES='0',JAX_PLATFORMS='tt,cpu');folder=directory();folder.mkdir(parents=True,exist_ok=True)
    if (folder/'export.json').exists():raise FileExistsError('Preserve all-row graph export')
    temporary=folder/f'tmp-{os.getpid()}';temporary.mkdir();os.environ['TMPDIR']=str(temporary)
    report=dict(state='initializing',passed=False,pid=os.getpid(),native_verified=False,task_success=False,started_at=now());write_json(folder/'build.json',report)
    site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import jax
            from .jax_linalg import install_tt_lowerings
            from .jax_mjx_compat import install
            cpu=jax.devices('cpu')[0];install_tt_lowerings();install()
            with jax.default_device(cpu):programs=build()
            reference,r=checked_reference();c=read_json(reference/'contract.json');passed=[]
            compiled=jax.jit(programs['constraints'][0],backend='cpu',compiler_options=r['cpu_constraints_compiler_options'])
            for case in r['cases']:
                i=case['case']
                with np.load(reference/f'case-{i}-constraint-inputs.npz') as a:values=[jax.device_put(a[str(n)],cpu) for n in c['input_leaves']]
                actual=compiled(*values)
                with np.load(reference/f'case-{i}-constraint-reference.npz') as a:
                    for name,value in zip(c['outputs'],actual):np.testing.assert_allclose(value,a[name],rtol=1e-6,atol=1e-5)
                passed.append(i)
            from tt_jax import codegen_py
            for name,(function,values) in programs.items():
                report.update(state='exporting',program=name);write_json(folder/'build.json',report);print('ALLROWS_EXPORT',name,flush=True)
                codegen_py(function,*[jax.device_put(value,jax.devices('tt')[0]) for value in values],compiler_options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'},export_path=str(folder/name/'codegen'))
            report.update(state='exported',passed=True,sources_sha256=sources(),reference_sha256=digest(reference/'reference.json'),reconstructed_cpu_cases=passed,
                graphs_sha256={name:digest(folder/name/'codegen/graph_0/main.py') for name in programs},force_expansion='identity-full-37521',
                scope='All original37521-row graphs only; actual device numerics/continuous physics/speed remain separate')
            write_json(folder/'export.json',report)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:write_json(folder/'build.json',{**report,'checked_at':now()})
    return report


def checked_export():
    reference,r=checked_reference();folder=directory();e=read_json(folder/'export.json',{})
    if not e.get('passed') or e.get('sources_sha256')!=sources() or e.get('reference_sha256')!=digest(reference/'reference.json') \
            or e.get('reconstructed_cpu_cases')!=list(range(33)) or set(e.get('graphs_sha256',{}))!={'constraints','newton'} \
            or not closed({str(folder/name/'codegen/graph_0/main.py'):sha for name,sha in e.get('graphs_sha256',{}).items()}):
        raise ValueError('Complete current full all-row graph export required')
    return e


def native():
    e=checked_export();reference,r=checked_reference();c=read_json(reference/'contract.json');folder=directory();path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve all-row physical attempt')
    os.environ['TT_VISIBLE_DEVICES']='0';device=None
    report=dict(state='initializing',passed=False,pid=os.getpid(),cases=[],sources_sha256=sources(),export_sha256=digest(folder/'export.json'),
        graphs_sha256=e['graphs_sha256'],physics_cpu_fallback=False,native_verified=False,full_physics_integration_verified=False,speedup_verified=False,task_success=False,started_at=now())
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            write_json(path,report)
            import torch,ttnn
            from .generated_runtime import device_only
            from .decplm_world import Program
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            if device.arch()!=ttnn.Arch.BLACKHOLE:raise ValueError('Pinned Blackhole required')
            programs={name:Program(folder/name/'codegen/graph_0',utils) for name in e['graphs_sha256']}
            def upload(x):return ttnn.from_torch(torch.from_numpy(np.asarray(x,dtype='float32').copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            for case in r['cases']:
                i=case['case']
                with np.load(reference/f'case-{i}-constraint-inputs.npz') as a:values=[upload(a[str(n)]) for n in c['input_leaves']]
                with device_only(utils):constraints=programs['constraints'](values)
                arrays={name:ttnn.to_torch(value).numpy().copy() for name,value in zip(c['outputs'],constraints)}
                np.savez(folder/f'case-{i}-constraints.npz',**arrays);errors={}
                with np.load(reference/f'case-{i}-constraint-reference.npz') as a:
                    for name,value in arrays.items():errors[name]=float(abs(value-a[name]).max());np.testing.assert_allclose(value,a[name],rtol=1e-4,atol=1e-4)
                with np.load(reference/f'case-{i}-newton-inputs.npz') as a:inputs=[upload(a[str(n)]) for n in range(5)]
                inputs.extend(constraints);stop=False
                for iteration in range(50):
                    with device_only(utils,allow_control_scalars=True):out=programs['newton'](inputs);inputs[0]=out[0];stop=utils.get_scalar_from_tensor(out[3])
                    if stop:break
                if not stop:raise ValueError('Native all-row Newton did not converge within original50iterations')
                actual={str(i):ttnn.to_torch(value).numpy().copy() for i,value in enumerate(out)};np.savez(folder/f'case-{i}-newton.npz',**actual)
                with np.load(reference/f'case-{i}-newton-reference.npz') as a:
                    error=float(abs(actual['0']-a['0']).max());np.testing.assert_allclose(actual['0'],a['0'],rtol=1e-4,atol=1e-2)
                if case['max_c_qacc_error'] is not None and (error+case['max_c_qacc_error'])*.005>=1e-3:raise ValueError('Conservative native/C qacc bound exceeds original velocity budget')
                row=dict(case=i,passed=True,kind=case['kind'],constraint_errors=errors,max_cpu_qacc_error=error,iterations=iteration+1)
                report['cases'].append(row);report['state']='running';write_json(path,report);print('ALLROWS_NATIVE_CASE',row,flush=True)
            # Full row addressing is identity; validate the native clone used by
            # the world adapter on every original observer/limit/contact row.
            sentinel=np.arange(37521,dtype='float32')+1;source=upload(sentinel)
            with device_only(utils):copy=ttnn.clone(source)
            actual=ttnn.to_torch(copy).numpy().copy();np.testing.assert_array_equal(actual,sentinel);np.savez(folder/'force-identity.npz',actual=actual)
            report.update(state='checked',passed=True,native_verified=True,all_original_rows_preserved=True,all_rows_force_expansion_exact=True,
                outputs_sha256={p.name:digest(p) for p in folder.glob('*.npz')})
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['export','native']);args=p.parse_args();{'export':export,'native':native}[args.mode]()
