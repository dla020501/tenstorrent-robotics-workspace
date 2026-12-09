"""Real-header build and physical chip0 full implicit solve verification."""
import argparse
import fcntl
import os
from pathlib import Path
import shlex
import subprocess
import sys
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_precision_implicit import directory,checked as reference,FIELDS,effective


def sources():
    c=reference()
    paths=[Path(__file__),ROOT/'tt_isaac/mujoco_precision_implicit_runtime.py',
        ROOT/'tt_isaac/kernels/mujoco_precision_implicit_reader.cpp',directory()/'contract.json']
    return {**c['sources_sha256'],**{str(p):digest(p) for p in paths}}


def prepare():
    hashes=sources();folder=directory()
    if (folder/'device-contract.json').exists():raise FileExistsError('Preserve real-header implicit build')
    c=read_json(DATA/'decplm/mujoco-adaptive/nativeccd-noc-v1/device-contract.json')
    command=c['kernels']['geometry']['command'].copy()
    command[command.index('-c')+1]=str(ROOT/'tt_isaac/kernels/mujoco_precision_implicit_reader.cpp')
    command[command.index('-o')+1]=str(folder/'implicit-bh.o')
    command[command.index('-MF')+1]=str(folder/'implicit-bh.d')
    i=next(i for i,v in enumerate(command) if v.startswith('-DKERNEL_COMPILE_TIME_ARGS='))
    command[i]='-DKERNEL_COMPILE_TIME_ARGS=2,256,2,256,2,256,2,256,2,1024,2,256,2,512'
    result=subprocess.run(command,capture_output=True,text=True)
    (folder/'compile.log').write_text(result.stdout+result.stderr)
    if result.returncode:raise RuntimeError('Original implicit real-header build failed')
    frames=[]
    for line in (folder/'implicit-bh.su').read_text().splitlines():
        name,amount,kind=line.split('\t');frames.append(dict(function=name,bytes=int(amount),kind=kind))
    total=sum(row['bytes'] for row in frames)
    if not 0<total<=6144 or any(row['kind']!='static' for row in frames):raise ValueError('Static stack budget exceeded')
    deps=shlex.split((folder/'implicit-bh.d').read_text().replace('\\\n',' ').split(':',1)[1])
    report=dict(passed=True,sources_sha256=hashes,command=command,frames=frames,all_emitted_frame_sum_bytes=total,
        header_dependencies_sha256={p:digest(p) for p in deps},compiler_sha256=digest(command[0]),
        outputs_sha256={name:digest(folder/name) for name in ('implicit-bh.o','implicit-bh.d','implicit-bh.su','compile.log')},
        native_verified=False,connected_physics_verified=False,task_success=False,checked_at=now())
    write_json(folder/'device-contract.json',report);print('PRECISION_IMPLICIT_COMPILED',total,flush=True);return report


def checked():
    c=read_json(directory()/'device-contract.json',{})
    if (not c.get('passed') or c.get('sources_sha256')!=sources() or not closed(c.get('header_dependencies_sha256'))
        or c.get('compiler_sha256')!=digest(c['command'][0])
        or not closed({str(directory()/k):v for k,v in c.get('outputs_sha256',{}).items()})):
        raise ValueError('Current real-header implicit solve build required')
    return c


def native():
    checked();c=reference();folder=directory();path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve implicit native component attempt')
    os.environ['TT_VISIBLE_DEVICES']='0'
    report=dict(state='initializing',passed=False,pid=os.getpid(),device=0,cases=[],sources_sha256=sources(),
        contract_sha256=digest(folder/'contract.json'),device_contract_sha256=digest(folder/'device-contract.json'),
        native_verified=False,physics_cpu_fallback=False,connected_physics_verified=False,task_success=False,started_at=now())
    device=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            write_json(path,report)
            import torch,ttnn
            from .generated_runtime import device_only
            from .mujoco_precision_implicit_runtime import DeviceImplicit
            torch.set_num_threads(1)
            sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            with np.load(folder/'metadata.npz') as a:metadata=a['real'].copy()
            solver=DeviceImplicit(device,utils,metadata)
            def upload(value):return ttnn.from_torch(torch.from_numpy(value.copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            for spec in c['cases']:
                with np.load(folder/spec['file']) as a:values={k:a[k].copy() for k in a.files}
                inputs=[upload(values[k]) for k in FIELDS]
                with device_only(utils):outputs=solver(*inputs)
                ttnn.synchronize_device(device)
                raw=ttnn.to_torch(solver.raw).numpy().copy().view('float64').ravel()
                acceleration=ttnn.to_torch(outputs[0]).numpy().copy()
                matrix,rhs=effective(values,metadata)
                error=float(abs(raw[:54]-values['expected']).max());residual=float(abs(matrix@raw[:54]-rhs).max())
                name=f"actual-{spec['case']}.npz"
                np.savez(folder/name,raw=raw,acceleration=acceleration,**{k:ttnn.to_torch(t).numpy().copy() for k,t in zip(FIELDS,inputs,strict=True)})
                row=dict(case=spec['case'],file=name,output_sha256=digest(folder/name),maximum_error=error,residual=residual,passed=False)
                report['cases'].append(row);write_json(path,report)
                np.testing.assert_allclose(raw[:54],values['expected'],rtol=1e-10,atol=1e-9)
                np.testing.assert_array_equal(acceleration,raw[:54].astype('float32'))
                np.testing.assert_array_equal(raw[54:],np.r_[54.,np.zeros(9)])
                if residual>1e-9:raise AssertionError('Device implicit residual exceeds bound')
                row['passed']=True;report['state']='running';write_json(path,report)
                if spec['case']%16==0:print('PRECISION_IMPLICIT_NATIVE',spec['case'],error,residual,flush=True)
            report.update(state='checked',passed=True,native_verified=True,maximum_error=max(r['maximum_error'] for r in report['cases']))
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('prepare','native'));args=p.parse_args()
    {'prepare':prepare,'native':native}[args.mode]()
