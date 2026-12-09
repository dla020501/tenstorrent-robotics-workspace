"""Physical proof for the expanded observer/ground solver program bridge."""
import argparse
import fcntl
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
def directory():return DATA/'decplm/mujoco-adaptive/nativeccd-ground-tiled-v1'


def checked_reference():
    from .mujoco_nativeccd_ground_reference import sources
    d=directory();r=read_json(d/'reference.json',{})
    if not r.get('passed') or r.get('sources_sha256')!=sources() or len(r.get('cases',[]))!=8 \
            or {v.get('case') for v in r['cases']}!=set(range(8)) or not all(v.get('passed') for v in r['cases']) \
            or r.get('constraint_rows')!=246 or r.get('full_constraint_rows')!=37521 or not r.get('all_rows_force_expansion_exact'):
        raise ValueError('Require current complete original expanded-ground CPU proof')
    for p,sha in r['recorded_sources_sha256'].items():
        if not Path(p).is_file() or digest(p)!=sha:raise ValueError('Recorded policy fixture changed')
    for name,sha in r['fixtures_sha256'].items():
        if Path(name).name!=name or not (d/name).is_file() or digest(d/name)!=sha:raise ValueError('Ground CPU fixture changed')
    return r


def sources():
    r=checked_reference();d=directory()
    return {**r['sources_sha256'],**{str(p):digest(p) for p in (Path(__file__),d/'reference.json',d/'contract.json',
        ROOT/'tt_isaac/mujoco_nativeccd_ground_tiled_bridge.py',ROOT/'tt_isaac/decplm_world.py',ROOT/'tt_isaac/generated_runtime.py',DATA/'decplm/pipeline/kinematics/graph_0/utils.py')}}


def programs(world):
    from .mujoco_ground_variant import target
    from .mujoco_nativeccd_ground_tiled_bridge import program
    info=read_json(directory()/'contract.json')
    return {kind:program(kind,target()/kind/'codegen/graph_0',world.utils,info,world) for kind in ('constraints','newton','expand')}


def native():
    r=checked_reference();d=directory();path=d/'native.json'
    if path.exists():raise FileExistsError('Preserve physical expanded-ground bridge attempt')
    os.environ['TT_VISIBLE_DEVICES']='0';device=None
    report=dict(state='initializing',passed=False,pid=os.getpid(),cases=[],sources_sha256=sources(),reference_sha256=digest(d/'reference.json'),
        physics_cpu_fallback=False,full_physics_integration_verified=False,task_success=False,started_at=now())
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            write_json(path,report)
            import torch,ttnn
            torch.set_num_threads(1)
            from .generated_runtime import device_only
            sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            if device.arch()!=ttnn.Arch.BLACKHOLE:raise ValueError('Pinned Blackhole proof required')
            def upload(value):return ttnn.from_torch(torch.from_numpy(np.asarray(value,dtype='float32').copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            world=SimpleNamespace(ttnn=ttnn,utils=utils,upload=upload);stage=programs(world)
            report['graphs_sha256']={k:v.graph_sha256 for k,v in stage.items()}
            for case in r['cases']:
                i=case['case'];prefix=f'case-{i}'
                with np.load(d/(prefix+'-constraint-inputs.npz')) as a:inputs=[upload(a[str(n)]) for n in r['input_leaves']]
                with device_only(utils):constraints=stage['constraints'](inputs)
                actual={k:ttnn.to_torch(v).numpy().copy() for k,v in zip(('efc_J','efc_D','efc_aref'),constraints)}
                np.savez(d/(prefix+'-native-constraints.npz'),**actual);errors={}
                with np.load(d/(prefix+'-constraint-reference.npz')) as a:
                    for k,v in actual.items():
                        errors[k]=float(abs(v-a[k]).max());np.testing.assert_allclose(v,a[k],rtol=1e-4,atol=1e-4)
                with np.load(d/(prefix+'-newton-inputs.npz')) as a:inputs=[upload(a[str(n)]) for n in range(5)]
                inputs.extend(constraints)
                for count in range(50):
                    with device_only(utils,allow_control_scalars=True):
                        outputs=stage['newton'](inputs);inputs[0]=outputs[0];stop=utils.get_scalar_from_tensor(outputs[3])
                    if stop:break
                if not stop:raise ValueError('Native ground Newton exceeded unchanged model limit')
                raw={str(n):ttnn.to_torch(v).numpy().copy() for n,v in enumerate(outputs)}
                np.savez(d/(prefix+'-native-newton.npz'),**raw)
                with np.load(d/(prefix+'-newton-reference.npz')) as a:
                    error=float(abs(raw['0']-a['0']).max());np.testing.assert_allclose(raw['0'],a['0'],rtol=1e-4,atol=1e-2)
                    if error*.005>=1e-3:raise ValueError('Native ground qacc exceeds original velocity budget')
                row=dict(case=i,step=case['step'],passed=True,constraint_errors=errors,max_cpu_qacc_error=error,iterations=count+1)
                report['cases'].append(row);report['state']='running';write_json(path,report);print('NATIVECCD_GROUND_NATIVE',row,flush=True)
            with np.load(d/'force-expansion.npz') as a:sentinel=a['input'].copy();expected=a['expected'].copy()
            with device_only(utils):force=stage['expand']([upload(sentinel)])[0]
            actual=ttnn.to_torch(force).numpy().copy();np.testing.assert_array_equal(actual,expected)
            np.savez(d/'native-force-expansion.npz',actual=actual)
            report.update(state='checked',passed=True,all_rows_force_expansion_exact=True,
                outputs_sha256={p.name:digest(p) for p in d.glob('*native*.npz')})
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    return report


def checked_native():
    checked_reference();d=directory();n=read_json(d/'native.json',{})
    if not n.get('passed') or n.get('sources_sha256')!=sources() or n.get('reference_sha256')!=digest(d/'reference.json') \
            or len(n.get('cases',[]))!=8 or {r.get('case') for r in n['cases']}!=set(range(8)) \
            or not all(r.get('passed') for r in n['cases']) or not n.get('all_rows_force_expansion_exact') or not n.get('outputs_sha256'):
        raise ValueError('Require complete physical expanded-ground constraints/Newton/observer proof')
    for name,sha in n['outputs_sha256'].items():
        if Path(name).name!=name or not (d/name).is_file() or digest(d/name)!=sha:raise ValueError('Physical ground bridge output changed')
    return n


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['native','check']);a=p.parse_args();{'native':native,'check':checked_native}[a.mode]()
