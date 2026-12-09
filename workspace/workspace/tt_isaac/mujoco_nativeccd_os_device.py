"""Independent-C proof then chip0 execution of complete native CCD equations.

Only scalar RISC software FP64 is claimed. No full-physics or speedup claim.
"""
import argparse
import ctypes
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
def directory():return DATA/'decplm/mujoco-adaptive/nativeccd-os-v1'


def sources():
    from .mujoco_nativeccd_reference import sources as base
    return {**base(),**{str(p):digest(p) for p in [Path(__file__),ROOT/'tt_isaac/mujoco_nativeccd_device_build.py',
        *[ROOT/'tt_isaac/kernels'/n for n in ('mujoco_nativeccd_device_port.hpp','mujoco_nativeccd_device_api.cpp','mujoco_nativeccd_reader.cpp','mujoco_nativeccd_os_reader.cpp')]]}}


def closed(mapping):
    return bool(mapping) and all(Path(p).is_file() and digest(p)==sha for p,sha in mapping.items())


def reference_checked():
    from .mujoco_nativeccd_reference import sources as reference_sources
    d=directory();r=read_json(d/'reference.json',{})
    if not r.get('passed') or len(r.get('cases',[]))!=4112 or r.get('tables')!=144 or r.get('warning_cases')!=0 \
            or not all(c.get('passed') for c in r['cases']) or r.get('sources_sha256')!=reference_sources() \
            or not closed(r.get('recorded_sources_sha256')) or not closed(r.get('oracle_sources_sha256')):
        raise ValueError('Require complete current independent C4112 reference')
    for name,key in [('all-cases.npz','output_sha256'),('geometry.npz','geometry_sha256'),('portable.so','library_sha256'),('oracle.so','oracle_sha256')]:
        if not (d/name).is_file() or digest(d/name)!=r.get(key):raise ValueError('CCD reference artifact changed: '+name)
    return r


def prepare():
    reference_checked();d=directory()
    if (d/'device-contract.json').exists():raise FileExistsError('Preserve native CCD contract')
    subprocess.run(['g++','-std=c++17','-O2','-ffp-contract=off','-fPIC','-shared',str(ROOT/'tt_isaac/kernels/mujoco_nativeccd_device_api.cpp'),'-o',str(d/'device.so')],check=True)
    lib=ctypes.CDLL(str(d/'device.so'));lib.nativeccd_workspace_bytes.restype=ctypes.c_uint
    size=lib.nativeccd_workspace_bytes();workspace=ctypes.create_string_buffer(size);ctypes.memset(workspace,0xa5,size)
    scalar=ctypes.POINTER(ctypes.c_double);integer=ctypes.POINTER(ctypes.c_int);single=ctypes.POINTER(ctypes.c_float)
    f=lib.nativeccd_contacts;f.argtypes=[scalar,integer,single,integer,scalar,scalar,ctypes.c_void_p];f.restype=ctypes.c_int
    with np.load(d/'all-cases.npz') as a:arrays={k:a[k].copy() for k in a.files}
    with np.load(d/'geometry.npz') as a:geometry=a['packed'].copy()
    rows=[];actual=[];allstats=[]
    for i,(x,pair,expected,count) in enumerate(zip(arrays['inputs'],arrays['pair_indices'],arrays['expected'],arrays['counts'])):
        packed=geometry[pair];descriptor=packed[2:10].view('int32');vertices=packed[16:].view('float32');graphs=packed[16+3*int(descriptor[2:4].sum()):].view('int32')
        out=np.full(13,np.nan);stats=np.zeros(8)
        n=f(x.ctypes.data_as(scalar),descriptor.ctypes.data_as(integer),vertices.ctypes.data_as(single),graphs.ctypes.data_as(integer),out.ctypes.data_as(scalar),stats.ctypes.data_as(scalar),workspace)
        error=float(abs(out-expected).max()) if count else 0.
        passed=bool(n==count and (not count or np.allclose(out,expected,atol=5e-10,rtol=5e-10)) and stats[3]==0)
        rows.append(dict(case=i,passed=passed,contacts=n,expected_contacts=int(count),maximum_error=error));actual.append(out);allstats.append(stats)
        if not passed:raise AssertionError('Explicit DFS differs from original C: '+str(rows[-1]))
    np.savez(d/'device-cpu-output.npz',actual=np.array(actual),stats=np.array(allstats))
    compiler='/opt/tenstorrent/sfpi/compiler/bin/riscv-tt-elf-g++'
    compile_command=[compiler,'-mcpu=tt-bh','-mabi=ilp32','-std=c++17','-Os','-ffp-contract=off','-fno-exceptions','-fno-rtti','-fstack-usage',
        '-ffunction-sections','-fdata-sections','-c',str(ROOT/'tt_isaac/kernels/mujoco_nativeccd_device_api.cpp'),'-o',str(d/'device-bh.o')]
    subprocess.run(compile_command,check=True)
    link_command=[compiler,'-mcpu=tt-bh','-mabi=ilp32','-nostdlib','-static','-Wl,-e,nativeccd_contacts,--gc-sections',str(d/'device-bh.o'),
        '-Wl,--start-group','-lgcc','-lm','-lc','-Wl,--end-group','-o',str(d/'device-bh.elf')]
    subprocess.run(link_command,check=True)
    stack=[]
    for line in (d/'device-bh.su').read_text().splitlines():
        name,amount,kind=line.split('\t');stack.append(dict(function=name,bytes=int(amount),kind=kind))
    # No recursion remains. Sum of ALL emitted frames conservatively exceeds any
    # individual collision call chain; retain additional space for soft-float/libm.
    if sum(v['bytes'] for v in stack)>6144 or any(v['kind']!='static' for v in stack):raise ValueError('Scalar collision stack budget exceeded')
    report=dict(state='prepared',passed=True,cases=rows,maximum_error=max(r['maximum_error'] for r in rows),
        sources_sha256=sources(),reference_sha256=digest(d/'reference.json'),expected_sha256=digest(d/'all-cases.npz'),geometry_sha256=digest(d/'geometry.npz'),
        workspace_host_bytes=size,workspace_capacity_bytes=122880,per_core_cb_bytes=262144,
        cpu_output_sha256=digest(d/'device-cpu-output.npz'),library_sha256=digest(d/'device.so'),
        cross_compile=dict(passed=True,command=compile_command,link_command=link_command,elf_sha256=digest(d/'device-bh.elf'),
            stack_sha256=digest(d/'device-bh.su'),all_emitted_frame_sum_bytes=sum(v['bytes'] for v in stack),frames=stack),
        native_verified=False,task_success=False,scope='Complete original single-contact native CCD; explicit iterative DFS order; CPU4112 and RISC link only',checked_at=now())
    write_json(d/'device-contract.json',report);print('NATIVECCD_DEVICE_PREPARED',len(rows),size,report['cross_compile']['all_emitted_frame_sum_bytes'],flush=True);return report


def checked():
    reference_checked();d=directory();c=read_json(d/'device-contract.json',{})
    if not c.get('passed') or c.get('sources_sha256')!=sources() or len(c.get('cases',[]))!=4112 or not all(v.get('passed') for v in c['cases']):
        raise ValueError('Require complete current explicit-stack CCD proof')
    for name,key in [('reference.json','reference_sha256'),('all-cases.npz','expected_sha256'),('geometry.npz','geometry_sha256'),
                     ('device-cpu-output.npz','cpu_output_sha256'),('device.so','library_sha256')]:
        if not (d/name).is_file() or digest(d/name)!=c.get(key):raise ValueError('CCD device artifact changed: '+name)
    for name,key in [('device-bh.elf','elf_sha256'),('device-bh.su','stack_sha256')]:
        if not (d/name).is_file() or digest(d/name)!=c.get('cross_compile',{}).get(key):raise ValueError('CCD cross artifact changed')
    return c


def native():
    c=checked();d=directory();path=d/'native.json'
    if path.exists():raise FileExistsError('Preserve preceding physical CCD attempt')
    os.environ['TT_VISIBLE_DEVICES']='0';device=None
    report=dict(state='initializing',passed=False,pid=os.getpid(),contract_sha256=digest(d/'device-contract.json'),sources_sha256=sources(),
        native_verified=False,task_success=False,physics_cpu_fallback=False,scope='Packed native CCD fixture execution only; actual full-scene integration and speedup pending',started_at=now())
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            write_json(path,report)
            import torch,ttnn
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            from .generated_runtime import device_only
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            if device.arch()!=ttnn.Arch.BLACKHOLE:raise ValueError('Pinned Blackhole build required')
            with np.load(d/'all-cases.npz') as a:inputs=a['inputs'].copy();pairs=a['pair_indices'].copy();expected=a['expected'].copy();counts=a['counts'].copy()
            with np.load(d/'geometry.npz') as a:geometry=a['packed'].reshape(-1,2048).copy()
            packed=np.zeros((len(inputs),96),dtype='uint32');packed[:,:64]=inputs.view('uint32').reshape(len(inputs),64);packed[:,64]=pairs
            source=ttnn.from_torch(torch.from_numpy(packed),dtype=ttnn.uint32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            metadata=ttnn.from_torch(torch.from_numpy(geometry),dtype=ttnn.uint32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            output=ttnn.from_torch(torch.zeros((len(inputs),64),dtype=torch.uint32),dtype=ttnn.uint32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            grid=device.compute_with_storage_grid_size();n=min(grid.x*grid.y,120);coords=[ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(n)]
            cores=ttnn.CoreRangeSet([ttnn.CoreRange(p,p) for p in coords]);args=ttnn.RuntimeArgs()
            for i,p in enumerate(coords):args[p.x][p.y]=[source.buffer_address(),metadata.buffer_address(),output.buffer_address(),i,n,len(inputs)]
            accessors=[v for tensor in (source,metadata,output) for v in ttnn.TensorAccessorArgs(tensor).get_compile_time_args()]
            kernel=ttnn.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels/mujoco_nativeccd_os_reader.cpp'),core_ranges=cores,
                compiler_include_paths=[str(ROOT/'tt_isaac/kernels')],compile_time_args=accessors,runtime_args=args,config=ttnn.ReaderConfigDescriptor())
            cb=ttnn.CBDescriptor(total_size=262144,core_ranges=cores,format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0,data_format=ttnn.uint32,page_size=4096)])
            program=ttnn.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[])
            report.update(state='running',cores=n,cases_expected=len(inputs),device_risc_software_fp64=True);write_json(path,report)
            start=time.perf_counter()
            with device_only(utils):ttnn.generic_op([source,metadata,output],program)
            ttnn.synchronize_device(device);elapsed=time.perf_counter()-start
            raw=ttnn.to_torch(output).numpy().copy();np.savez(d/'native-output.npz',packed=raw)
            values=raw.copy().view('float64').reshape(len(inputs),32);cases=[]
            for i,(e,count) in enumerate(zip(expected,counts)):
                count=int(count);actual=values[i,1:14];n=int(values[i,0]);stats=values[i,14:22]
                error=float(abs(actual-e).max()) if count else 0.
                passed=bool(n==count and (not count or np.allclose(actual,e,rtol=5e-10,atol=5e-10)) and np.isfinite(stats).all() and stats[3]==0 and 0<stats[6]<=122880)
                cases.append(dict(case=i,contacts=n,expected_contacts=count,maximum_error=error,stats=stats.tolist(),passed=passed))
            report.update(cases=cases,output_sha256=digest(d/'native-output.npz'),elapsed_including_jit_seconds=elapsed,
                maximum_error=max(v['maximum_error'] for v in cases),workspace_device_bytes=int(values[0,20]))
            if not all(r['passed'] for r in cases):raise AssertionError('Device native CCD differs from independent C oracle')
            report.update(state='checked',passed=True,native_verified=True)
            print('NATIVECCD_NATIVE',len(cases),report['maximum_error'],elapsed,flush=True)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    return report


def checked_native():
    checked();d=directory();n=read_json(d/'native.json',{})
    if not n.get('passed') or not n.get('native_verified') or n.get('sources_sha256')!=sources() or n.get('contract_sha256')!=digest(d/'device-contract.json') \
            or len(n.get('cases',[]))!=4112 or not all(c.get('passed') for c in n['cases']) or not (d/'native-output.npz').is_file() \
            or n.get('output_sha256')!=digest(d/'native-output.npz'):
        raise ValueError('Require complete physical4112 native CCD proof')
    return n


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','check','native']);args=p.parse_args()
    {'prepare':prepare,'check':checked_native,'native':native}[args.mode]()
