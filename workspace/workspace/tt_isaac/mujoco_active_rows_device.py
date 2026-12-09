"""Cross-build and physically verify exact row mapping before Newton use."""
import argparse
import fcntl
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_active_rows_reference import directory,checked as cpu_checked,pack,expand,contact_indices,ROWS,LIMITS,CAPACITY


def sources():
    c=cpu_checked();paths=[Path(__file__),ROOT/'tt_isaac/mujoco_active_rows_runtime.py',directory()/'reference.json',
        ROOT/'tt_isaac/kernels/mujoco_active_rows_pack_reader.cpp',ROOT/'tt_isaac/kernels/mujoco_active_rows_expand_reader.cpp']
    return {**c['sources_sha256'],**{str(p):digest(p) for p in paths}}


def prepare():
    hashes=sources();folder=directory()
    if (folder/'device-contract.json').exists():raise FileExistsError('Preserve row-packing real-header build')
    base=read_json(DATA/'decplm/mujoco-adaptive/nativeccd-noc-v1/device-contract.json');kernels={}
    for name,args in [('pack','2,256,2,1024,2,1024,2,32,2,256,2,1024,2,1024,2,32,2,256,2,32'),
        ('expand','2,1024,2,256,2,32,2,1024')]:
        command=base['kernels']['geometry']['command'].copy()
        command[command.index('-c')+1]=str(ROOT/f'tt_isaac/kernels/mujoco_active_rows_{name}_reader.cpp')
        command[command.index('-o')+1]=str(folder/f'{name}-bh.o');command[command.index('-MF')+1]=str(folder/f'{name}-bh.d')
        index=next(i for i,v in enumerate(command) if v.startswith('-DKERNEL_COMPILE_TIME_ARGS='));command[index]='-DKERNEL_COMPILE_TIME_ARGS='+args
        result=subprocess.run(command,capture_output=True,text=True);(folder/f'{name}-compile.log').write_text(result.stdout+result.stderr)
        if result.returncode:raise RuntimeError('Original row-packing real-header build failed: '+name)
        frames=[]
        for line in (folder/f'{name}-bh.su').read_text().splitlines():
            function,amount,kind=line.split('\t');frames.append(dict(function=function,bytes=int(amount),kind=kind))
        if not 0<sum(r['bytes'] for r in frames)<=6144 or any(r['kind']!='static' for r in frames):raise ValueError('Static stack budget exceeded')
        deps=shlex.split((folder/f'{name}-bh.d').read_text().replace('\\\n',' ').split(':',1)[1])
        kernels[name]=dict(command=command,frames=frames,header_dependencies_sha256={p:digest(p) for p in deps},
            compiler_sha256=digest(command[0]),outputs_sha256={f'{name}-{suffix}':digest(folder/f'{name}-{suffix}') for suffix in ('bh.o','bh.d','bh.su','compile.log')})
    c=dict(passed=True,sources_sha256=hashes,kernels=kernels,native_verified=False,connected_physics_verified=False,task_success=False,checked_at=now())
    write_json(folder/'device-contract.json',c);print('ACTIVE_ROWS_COMPILED',flush=True);return c


def checked():
    d=read_json(directory()/'device-contract.json',{})
    if not d.get('passed') or d.get('sources_sha256')!=sources() or set(d.get('kernels',{}))!={'pack','expand'}:
        raise ValueError('Current row-packing cross-build required')
    for k in d['kernels'].values():
        if not closed(k['header_dependencies_sha256']) or k['compiler_sha256']!=digest(k['command'][0]) or not closed({str(directory()/p):v for p,v in k['outputs_sha256'].items()}):
            raise ValueError('Row-packing compiler dependencies/output changed')
    return d


def fixture(index):
    full=DATA/'decplm/mujoco-adaptive/allrows-solver-v2'
    with np.load(full/f'case-{index if index<33 else 0}-newton-inputs.npz') as a:values=[a[str(i)].copy() for i in range(8)]
    if index>=33:
        values[5][LIMITS:]=0.;values[7][LIMITS:]=0.
        if index==34:values[5][LIMITS+np.arange(CAPACITY+1)*3,0]=1.
        if index==35:
            values[5][LIMITS,0]=np.nextafter(np.float32(0),np.float32(1));values[7][LIMITS+3]=-0.
        if index==36:values[6][LIMITS+90]=np.nan
    return values


def native():
    checked();folder=directory();path=folder/'native-pack.json'
    if path.exists():raise FileExistsError('Preserve actual row packing attempt')
    os.environ['TT_VISIBLE_DEVICES']='0';device=None
    report=dict(state='initializing',passed=False,pid=os.getpid(),device=0,cases=[],sources_sha256=sources(),
        reference_sha256=digest(folder/'reference.json'),device_contract_sha256=digest(folder/'device-contract.json'),
        native_verified=False,connected_physics_verified=False,physics_cpu_fallback=False,task_success=False,started_at=now())
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            write_json(path,report);import torch,ttnn
            from .generated_runtime import device_only
            from .mujoco_active_rows_runtime import DeviceActiveRows
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED);packer=DeviceActiveRows(device,utils)
            def upload(x):return ttnn.from_torch(torch.from_numpy(x.copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            sentinel=np.arange(ROWS,dtype='float32')+1;force=upload(sentinel)
            for index in range(37):
                values=fixture(index);jac,weight,target,friction=[upload(values[i]) for i in (5,6,7,4)]
                start=time.perf_counter()
                with device_only(utils):out=packer.pack(jac,weight,target,friction)
                ttnn.synchronize_device(device);seconds=time.perf_counter()-start
                actual=[ttnn.to_torch(t).numpy().copy() for t in out]
                status=ttnn.to_torch(packer.status).numpy().ravel().copy();mapping=ttnn.to_torch(packer.indices).numpy().ravel().copy()
                ids=contact_indices(values[5],values[7]);fallback=len(ids)>CAPACITY or not all(np.isfinite(x).all() for x in values)
                np.testing.assert_array_equal(status[:3],[int(fallback),len(ids),int(index==36)])
                np.testing.assert_array_equal(mapping[:min(len(ids),CAPACITY)],ids[:CAPACITY]);np.testing.assert_array_equal(mapping[min(len(ids),CAPACITY):],-1)
                if not fallback:
                    expected,_=pack(values)
                    for x,y in zip(actual,[expected[i] for i in (4,5,6,7)],strict=True):np.testing.assert_array_equal(x,y)
                with device_only(utils):expanded=packer.expand(force)
                expanded=ttnn.to_torch(expanded).numpy().copy()
                if fallback:assert np.isnan(expanded).all()
                else:np.testing.assert_array_equal(expanded,expand(sentinel,ids))
                file=f'pack-{index}.npz';np.savez(folder/file,friction=actual[0],jac=actual[1],weight=actual[2],target=actual[3],mapping=mapping,status=status,expanded=expanded)
                row=dict(case=index,passed=True,contacts=len(ids),fallback=fallback,seconds_instrumented=seconds,file=file,output_sha256=digest(folder/file))
                report['cases'].append(row);report['state']='running';write_json(path,report);print('ACTIVE_ROWS_NATIVE_PACK',index,len(ids),fallback,seconds,flush=True)
            report.update(state='checked',passed=True,native_verified=True,all_original_row_addresses_preserved=True)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('prepare','native'));args=p.parse_args();{'prepare':prepare,'native':native}[args.mode]()
