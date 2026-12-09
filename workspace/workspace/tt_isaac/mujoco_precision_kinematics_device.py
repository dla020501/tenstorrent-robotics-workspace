"""Actual full-scene FP64 C kinematics on device; no dynamics credit."""
import argparse
import fcntl
import os
from pathlib import Path
import shlex
import subprocess
import sys
import numpy as np
from .storage import ROOT, DATA, read_json, write_json, now, device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_precision_kinematics import directory, checked as checked_reference, OUTPUTS


def sources():
    c = checked_reference()
    paths = [Path(__file__), ROOT / 'tt_isaac/mujoco_precision_kinematics_runtime.py',
        ROOT / 'tt_isaac/kernels/mujoco_precision_kinematics_reader.cpp', directory() / 'contract.json']
    return {**c['sources_sha256'], **{str(p): digest(p) for p in paths}}


def prepare():
    hashes = sources(); folder = directory()
    if (folder / 'device-contract.json').exists():
        raise FileExistsError('Preserve kinematic cross build')
    base = read_json(folder.parent / 'precision-integrator-v1/device-contract.json')
    command = base['command'].copy()
    command[command.index('-c')+1] = str(ROOT / 'tt_isaac/kernels/mujoco_precision_kinematics_reader.cpp')
    command[command.index('-o')+1] = str(folder / 'kinematics-bh.o')
    command[command.index('-MF')+1] = str(folder / 'kinematics-bh.d')
    pages = [896, 8192, 4096, 256] + [32]*11 + [1024]
    i = next(i for i, arg in enumerate(command) if arg.startswith('-DKERNEL_COMPILE_TIME_ARGS='))
    command[i] = '-DKERNEL_COMPILE_TIME_ARGS=' + ','.join(str(v) for page in pages for v in (2, page))
    result = subprocess.run(command, capture_output=True, text=True)
    (folder / 'compile-device.log').write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError('Original kinematics real-header RISC build failed')
    frames = []
    for line in (folder / 'kinematics-bh.su').read_text().splitlines():
        name, amount, kind = line.split('\t'); frames.append(dict(function=name, bytes=int(amount), kind=kind))
    total = sum(row['bytes'] for row in frames)
    if not 0 < total <= 6144 or any(row['kind'] != 'static' for row in frames):
        raise ValueError('Kinematic RISC stack budget exceeded')
    deps = shlex.split((folder / 'kinematics-bh.d').read_text().replace('\\\n', ' ').split(':', 1)[1])
    report = dict(passed=True, sources_sha256=hashes, command=command, frames=frames, all_emitted_frame_sum_bytes=total,
        compiler_sha256=digest(command[0]), header_dependencies_sha256={p:digest(p) for p in deps},
        outputs_sha256={name:digest(folder/name) for name in ('kinematics-bh.o','kinematics-bh.d','kinematics-bh.su','compile-device.log')},
        native_verified=False, connected_physics_verified=False, task_success=False, checked_at=now())
    write_json(folder / 'device-contract.json', report)
    print('PRECISION_KINEMATICS_COMPILED', total, flush=True)
    return report


def checked():
    folder=directory(); c=read_json(folder/'device-contract.json',{})
    if (not c.get('passed') or c.get('sources_sha256')!=sources() or not closed(c.get('header_dependencies_sha256'))
        or c.get('compiler_sha256')!=digest(c['command'][0])
        or not closed({str(folder/name):sha for name,sha in c.get('outputs_sha256',{}).items()})):
        raise ValueError('Current original kinematics RISC build required')
    return c


def native():
    checked(); c=checked_reference(); folder=directory(); path=folder/'native.json'
    if path.exists():
        raise FileExistsError('Preserve physical kinematic attempt')
    os.environ['TT_VISIBLE_DEVICES']='0'; device=None
    report=dict(state='initializing',passed=False,pid=os.getpid(),cases=[],device=0,
        contract_sha256=digest(folder/'contract.json'),device_contract_sha256=digest(folder/'device-contract.json'),
        sources_sha256=sources(),native_verified=False,connected_physics_verified=False,physics_cpu_fallback=False,
        task_success=False,started_at=now())
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            write_json(path,report)
            import torch,ttnn
            from .generated_runtime import device_only
            from .mujoco_precision_kinematics_runtime import DeviceKinematics
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            with np.load(folder/'metadata.npz') as a:
                real,integer=a['real'].copy(),a['integer'].copy()
            raw_state=ttnn.from_torch(torch.zeros((1,224),dtype=torch.uint32),dtype=ttnn.uint32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            detector=DeviceKinematics(device,utils,real,integer,raw_state,c['layout']['padded_doubles'])
            for spec in c['cases']:
                with np.load(folder/spec['file']) as a:
                    qpos,expected=a['qpos'].copy(),a['expected'].copy()
                initial=np.r_[qpos,np.zeros(55)].astype('float64')
                uploaded=ttnn.from_torch(torch.from_numpy(initial.view('uint32').copy().reshape(1,224)),
                    dtype=ttnn.uint32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
                ttnn.copy(uploaded,raw_state)
                visible=ttnn.from_torch(torch.from_numpy(qpos.astype('float32')),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
                with device_only(utils):
                    output=detector(visible)
                ttnn.synchronize_device(device)
                raw=ttnn.to_torch(detector.raw).numpy().copy().view('float64').ravel()
                actual={name:ttnn.to_torch(value).numpy().copy() for (name,_),value in zip(OUTPUTS,output,strict=True)}
                file=f"actual-{spec['case']}.npz";np.savez(folder/file,raw=raw,input_qpos=qpos,**actual)
                errors=dict(raw=float(abs(raw[:len(expected)]-expected).max()))
                row=dict(case=spec['case'],kind=spec['kind'],file=file,output_sha256=digest(folder/file),errors=errors,passed=False)
                report['cases'].append(row);write_json(path,report)
                np.testing.assert_allclose(raw[:len(expected)],expected,rtol=1e-12,atol=1e-12)
                np.testing.assert_array_equal(raw[len(expected):],0.)
                for field in c['layout']['outputs']:
                    name,shape,start=field['name'],field['shape'],field['offset'];size=int(np.prod(shape))
                    reference=expected[start:start+size].reshape(shape).astype('float32')
                    errors[name]=float(abs(actual[name]-reference).max())
                    np.testing.assert_allclose(actual[name],reference,rtol=1e-6,atol=2e-7)
                row['passed']=True;report['state']='running';write_json(path,report)
                if spec['case']%24==0:
                    print('PRECISION_KINEMATICS_NATIVE',spec['case'],errors['raw'],flush=True)
            report.update(state='checked',passed=True,native_verified=True,maximum_raw_error=max(row['errors']['raw'] for row in report['cases']))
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
