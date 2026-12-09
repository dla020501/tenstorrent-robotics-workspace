"""Export and validate the expanded box-contact constraint/Newton programs."""
import argparse
import fcntl
import os
from pathlib import Path
import site
import sys

import numpy as np

from .storage import DATA,ROOT,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest


def directory():return DATA/'decplm/mujoco-adaptive/g293031-solver-device-v1'


def checked_reference():
    from .mujoco_g293031_solver import directory as reference_directory,sources as reference_sources
    folder=reference_directory();r=read_json(folder/'reference.json',{})
    if not r.get('passed') or r.get('full_contact_slots')!=12495 or r.get('full_constraint_rows')!=37521 \
            or r.get('contact_slots')!=8316 or r.get('constraint_rows')!=24984 or not r.get('all_rows_force_expansion_exact') \
            or len(r.get('cases',[]))!=6 or r.get('sources_sha256')!=reference_sources():
        raise ValueError('Require complete expanded full-scene CPU constraint/Newton proof')
    for p,sha in r['recorded_sources_sha256'].items():
        if not Path(p).is_file() or digest(p)!=sha:raise ValueError('Recorded solver fixture changed')
    for name,sha in r['fixtures_sha256'].items():
        if Path(name).name!=name or not (folder/name).is_file() or digest(folder/name)!=sha:
            raise ValueError('Expanded solver CPU output changed')
    return folder,r


def sources():
    folder,r=checked_reference()
    from . import jax_mjx_compat,jax_linalg
    files=[Path(__file__),Path(jax_mjx_compat.__file__),Path(jax_linalg.__file__),folder/'reference.json',folder/'contract.json']
    return {**r['sources_sha256'],**{str(p):digest(p) for p in files}}


def build():
    import jax
    import jax.numpy as jp
    import mujoco
    from mujoco import mjx
    from mujoco.mjx._src import constraint
    from .mujoco_cbox_layout import expand_state
    from .decplm_broadphase import metadata
    from .decplm_compact import subset_state
    from .mjx_partition import DataStage
    from .jax_newton import iteration
    reference,r=checked_reference();schema=read_json(DATA/'decplm/runtime/schema.json');names=schema['names']
    m=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));model=mjx.put_model(m);state=mjx.make_data(m)
    contacts,_,_=metadata(model,state);full,new_schema,_=expand_state(state.replace(contact=contacts),schema)
    groups=[g for g in new_schema['groups'] if g['id'] in r['groups']]
    compact,indices,rows=subset_state(full,groups)
    stage=DataStage('cbox-expanded-constraints',model,compact,constraint.make_constraint)
    leaves,_=jax.tree_util.tree_flatten(compact)
    dynamic={names[n] for n in ('contact.dist','contact.pos','contact.frame')}
    contact_indices={i for n,i in names.items() if n.startswith('contact.')}
    constants={i:leaves[i] for i in stage.inputs if i in contact_indices-dynamic or i==names['efc_type']}
    live=[i for i in stage.inputs if i not in constants]
    if live!=r['input_leaves']:raise ValueError('Expanded constraint dependencies changed')
    positions=[stage.outputs.index(names[n]) for n in r['outputs']]
    def constraints_program(*values):
        args=dict(zip(live,values));args.update(constants)
        for i in dynamic:
            if i in args:args[i]=jp.concatenate([args[i][g['contact_start']:g['contact_stop']] for g in groups])
        output=stage.function(*[args[i] for i in stage.inputs])
        return tuple(output[i] for i in positions)
    def newton_program(a,mass,smooth,free,friction,jac,weight,target):
        d=compact.replace(qM=mass,qfrc_smooth=smooth,qacc_smooth=free,contact=compact.contact.replace(friction=friction),
            efc_J=jac,efc_D=weight,efc_aref=target)
        return iteration(model,d,a)
    def expand_program(force):
        pieces=[force[:compact.nl]];cursor=0;offset=compact.nl
        for g in groups:
            start,stop=g['contact_start'],g['contact_stop']
            if start>cursor:pieces.append(jp.zeros((start-cursor)*3,dtype=force.dtype))
            length=(stop-start)*3;pieces.append(force[offset:offset+length]);cursor=stop;offset+=length
        if cursor<full.ncon:pieces.append(jp.zeros((full.ncon-cursor)*3,dtype=force.dtype))
        return (jp.concatenate(pieces),)
    with np.load(reference/'case-0-constraint-inputs.npz') as a:constraint_values=[jp.asarray(a[str(i)]) for i in live]
    with np.load(reference/'case-0-newton-inputs.npz') as a:newton_values=[jp.asarray(a[str(i)]) for i in range(8)]
    return dict(constraints=(constraints_program,constraint_values),newton=(newton_program,newton_values),
        expand=(expand_program,[jp.zeros(compact.nefc,dtype=jp.float32)]))


def export():
    os.environ.update(TT_VISIBLE_DEVICES='0',JAX_PLATFORMS='tt,cpu')
    folder=directory();folder.mkdir(parents=True,exist_ok=True)
    if (folder/'export.json').exists():raise FileExistsError('Preserve expanded native graph export')
    temporary=folder/f'tmp-{os.getpid()}';temporary.mkdir(exist_ok=True);os.environ['TMPDIR']=str(temporary)
    site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        import jax
        cpu=jax.devices('cpu')[0]
        from .jax_linalg import install_tt_lowerings
        from .jax_mjx_compat import install
        install_tt_lowerings();install()
        with jax.default_device(cpu): programs=build()
        reference,r=checked_reference();cpu_cases=[]
        # Reconstructed constants must reproduce the sealed independent CPU
        # fixture results before any physical export is accepted.
        compiled=jax.jit(programs['constraints'][0],backend='cpu')
        for case in r['cases']:
            i=case['case']
            with np.load(reference/f'case-{i}-constraint-inputs.npz') as a:values=[jax.device_put(a[str(n)],cpu) for n in r['input_leaves']]
            actual=compiled(*values)
            with np.load(reference/f'case-{i}-constraint-reference.npz') as a:
                for name,value in zip(r['outputs'],actual):np.testing.assert_allclose(value,a[name],rtol=1e-6,atol=1e-5)
            cpu_cases.append(i)
        from tt_jax import codegen_py
        for name,(function,values) in programs.items():
            print('CBOX_SOLVER_EXPORT',name,flush=True)
            codegen_py(function,*[jax.device_put(x,jax.devices('tt')[0]) for x in values],
                compiler_options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'},export_path=str(folder/name/'codegen'))
        report=dict(state='exported',passed=True,pid=os.getpid(),sources_sha256=sources(),reference_sha256=digest(reference/'reference.json'),
            reconstructed_cpu_cases=cpu_cases,graphs_sha256={name:digest(folder/name/'codegen/graph_0/main.py') for name in programs},
            full_physics_integration_verified=False,task_success=False,checked_at=now())
        write_json(folder/'export.json',report);return report


def checked_export():
    checked_reference();folder=directory();e=read_json(folder/'export.json',{})
    if not e.get('passed') or e.get('sources_sha256')!=sources() or set(e.get('graphs_sha256',{}))!={'constraints','newton','expand'}:
        raise ValueError('Require current expanded graph export')
    for name,sha in e['graphs_sha256'].items():
        if digest(folder/name/'codegen/graph_0/main.py')!=sha:raise ValueError('Expanded native graph changed')
    return e


def native():
    e=checked_export();reference,r=checked_reference();folder=directory();path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve expanded native solver test')
    os.environ['TT_VISIBLE_DEVICES']='0';device=None
    report=dict(state='initializing',passed=False,pid=os.getpid(),cases=[],sources_sha256=sources(),export_sha256=digest(folder/'export.json'),
        graphs_sha256=e['graphs_sha256'],physics_cpu_fallback=False,full_physics_integration_verified=False,task_success=False)
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import torch,ttnn
            torch.set_num_threads(1)
            from .generated_runtime import device_only
            from .decplm_world import Program
            sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            programs={name:Program(folder/name/'codegen/graph_0',utils) for name in e['graphs_sha256']}
            def upload(x):
                return ttnn.from_torch(torch.from_numpy(np.asarray(x,dtype='float32').copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            for case in r['cases']:
                i=case['case']
                with np.load(reference/f'case-{i}-constraint-inputs.npz') as a:values=[upload(a[str(n)]) for n in r['input_leaves']]
                with device_only(utils):constraints=programs['constraints'](values)
                actual={name:ttnn.to_torch(value).numpy().copy() for name,value in zip(r['outputs'],constraints)}
                np.savez(folder/f'case-{i}-constraints.npz',**actual)
                errors={}
                with np.load(reference/f'case-{i}-constraint-reference.npz') as a:
                    for name,value in actual.items():
                        errors[name]=float(abs(value-a[name]).max());np.testing.assert_allclose(value,a[name],rtol=1e-4,atol=1e-4)
                with np.load(reference/f'case-{i}-newton-inputs.npz') as a:inputs=[upload(a[str(n)]) for n in range(5)]
                inputs.extend(constraints)
                for count in range(50):
                    with device_only(utils,allow_control_scalars=True):
                        outputs=programs['newton'](inputs);inputs[0]=outputs[0];stop=utils.get_scalar_from_tensor(outputs[3])
                    if stop:break
                if not stop:raise ValueError('Native expanded Newton did not converge')
                raw={str(n):ttnn.to_torch(tensor).numpy().copy() for n,tensor in enumerate(outputs)}
                np.savez(folder/f'case-{i}-newton.npz',**raw)
                with np.load(reference/f'case-{i}-newton-reference.npz') as a:
                    qacc_error=float(abs(raw['0']-a['0']).max());np.testing.assert_allclose(raw['0'],a['0'],rtol=1e-4,atol=1e-2)
                    if not case['kind'].startswith('static-loaded-') and qacc_error*.005>=1e-3:raise ValueError('Native qacc error exceeds original velocity budget')
                row=dict(case=i,step=case['step'],passed=True,constraint_errors=errors,max_cpu_qacc_error=qacc_error,iterations=count+1)
                report['cases'].append(row);report['state']='running';write_json(path,report);print('CBOX_SOLVER_NATIVE',row,flush=True)
            with np.load(reference/'force-expansion.npz') as a:sentinel=a['input'].copy();expected=a['expected'].copy()
            with device_only(utils):force=programs['expand']([upload(sentinel)])[0]
            actual=ttnn.to_torch(force).numpy().copy();np.savez(folder/'force-expansion.npz',actual=actual)
            np.testing.assert_array_equal(actual,expected)
            report.update(state='checked',passed=True,all_rows_force_expansion_exact=True,
                outputs_sha256={p.name:digest(p) for p in folder.iterdir() if p.suffix=='.npz'})
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['export','native']);args=parser.parse_args()
    {'export':export,'native':native}[args.mode]()
