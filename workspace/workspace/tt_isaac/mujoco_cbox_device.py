"""Validate exact C box equations on the Blackhole device's scalar RISC cores.

FP64 is software arithmetic in device RISC code; not a tensor-core dtype claim.
Native validation acquires the shared chip0 lock before opening the device.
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


def directory():return ROOT/'outputs/tt_isaac/cbox-port-v1'


def sources():
    files=[Path(__file__),ROOT/'tt_isaac/mujoco_cbox_reference.py']
    files.extend(ROOT/'tt_isaac/kernels'/n for n in ('mujoco_cbox_support.hpp','mujoco_cbox_port.hpp','mujoco_cbox_api.cpp',
        'mujoco_cbox_workspace.hpp','mujoco_cbox_workspace_api.cpp','mujoco_cbox_reader.cpp'))
    return {str(p):digest(p) for p in files}


def reference_checked():
    d=directory();r=read_json(d/'reference.json',{})
    if not r.get('passed') or len(r.get('cases',[]))!=2073 or r.get('stats',{}).get('double',{}).get('failed')!=0:
        raise ValueError('Require complete C3.3.2 detector reference')
    for p,sha in {**r['sources_sha256'],**r['recorded_sources_sha256']}.items():
        if not Path(p).is_file() or digest(p)!=sha:raise ValueError('C box reference source changed')
    if r.get('output_sha256')!=digest(d/'all-cases.npz'):raise ValueError('C box expected outputs changed')
    return r


def prepare():
    r=reference_checked();d=directory()
    if (d/'device-contract.json').exists():raise FileExistsError('Preserve device validation contract')
    library=d/'workspace-double.so'
    subprocess.run(['g++','-std=c++17','-O2','-ffp-contract=off','-fPIC','-shared',str(ROOT/'tt_isaac/kernels/mujoco_cbox_workspace_api.cpp'),'-o',str(library)],check=True)
    lib=ctypes.CDLL(str(library));lib.cbox_workspace_bytes.restype=ctypes.c_uint
    size=lib.cbox_workspace_bytes();work=ctypes.create_string_buffer(size);ctypes.memset(work,0xA5,size)
    f=lib.cbox_contacts_workspace;f.argtypes=[ctypes.POINTER(ctypes.c_double),ctypes.POINTER(ctypes.c_double),ctypes.c_void_p];f.restype=ctypes.c_int
    with np.load(d/'all-cases.npz') as a:inputs=a['inputs'].copy();expected=a['expected'].copy()
    actuals=[];counts=[]
    for x,e in zip(inputs,expected):
        x=x.astype('float64');out=np.full((50,13),np.nan);n=f(x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),work)
        assert n==int(np.isfinite(e[:,0]).sum());np.testing.assert_array_equal(out[:n],e[:n]);actuals.append(out);counts.append(n)
    np.savez(d/'workspace-actual.npz',actual=np.array(actuals),counts=np.array(counts))
    compiler='/opt/tenstorrent/sfpi/compiler/bin/riscv-tt-elf-g++'
    compile_command=[compiler,'-mcpu=tt-bh','-mabi=ilp32','-std=c++17','-Os','-ffp-contract=off','-fno-exceptions','-fno-rtti','-fstack-usage',
        '-ffunction-sections','-fdata-sections','-c',str(ROOT/'tt_isaac/kernels/mujoco_cbox_workspace_api.cpp'),'-o',str(d/'workspace-bh.o')]
    subprocess.run(compile_command,check=True)
    link_command=[compiler,'-mcpu=tt-bh','-mabi=ilp32','-nostdlib','-static','-Wl,-e,cbox_contacts_workspace,--gc-sections',str(d/'workspace-bh.o'),
        '-Wl,--start-group','-lgcc','-lm','-lc','-Wl,--end-group','-o',str(d/'workspace-bh.elf')]
    subprocess.run(link_command,check=True)
    contract=dict(state='prepared',passed=True,cases=len(inputs),capacity=50,largest_observed_contact_count=max(counts),
        cpu_reference_sha256=digest(d/'reference.json'),expected_sha256=digest(d/'all-cases.npz'),sources_sha256=sources(),
        workspace_bytes=size,workspace_output_sha256=digest(d/'workspace-actual.npz'),library_sha256=digest(library),
        cross_compile=dict(passed=True,command=compile_command,link_command=link_command,elf_sha256=digest(d/'workspace-bh.elf'),stack_sha256=digest(d/'workspace-bh.su')),
        native_verified=False,task_success=False,scope='Complete CPU detector parity and standalone RISC cross-link; native dispatch and runtime capacity integration still required',checked_at=now())
    write_json(d/'device-contract.json',contract);print('CBOX_DEVICE_PREPARED',size,len(inputs),max(counts),flush=True);return contract


def checked():
    reference_checked();d=directory();c=read_json(d/'device-contract.json',{})
    if not c.get('passed') or c.get('sources_sha256')!=sources() or c.get('expected_sha256')!=digest(d/'all-cases.npz'):
        raise ValueError('Require current complete CPU/workspace/cross-compile proof')
    for file,key in [('reference.json','cpu_reference_sha256'),('workspace-actual.npz','workspace_output_sha256'),('workspace-double.so','library_sha256')]:
        if c.get(key)!=digest(d/file):raise ValueError('C box proof artifact changed')
    if c['cross_compile']['elf_sha256']!=digest(d/'workspace-bh.elf') or c['cross_compile']['stack_sha256']!=digest(d/'workspace-bh.su'):
        raise ValueError('C box cross-compile artifact changed')
    return c


def native():
    c=checked();d=directory();path=d/'native.json'
    if path.exists():raise FileExistsError('Preserve preceding physical C box test')
    os.environ['TT_VISIBLE_DEVICES']='0'
    report=dict(state='initializing',passed=False,pid=os.getpid(),contract_sha256=digest(d/'device-contract.json'),
        sources_sha256=sources(),native_verified=False,task_success=False,scope='Device RISC software FP64 collision detector; no full physics integration or speedup claim')
    device=None
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            write_json(path,report)
            import torch,ttnn
            torch.set_num_threads(1)
            sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            from .generated_runtime import device_only
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            if device.arch()!=ttnn.Arch.BLACKHOLE:raise ValueError('Pinned Blackhole scalar build required')
            with np.load(d/'all-cases.npz') as a:inputs=a['inputs'].copy();expected=a['expected'].copy()
            packed=np.zeros((len(inputs),64),dtype='uint32');packed[:,:62]=inputs.astype('float64').view('uint32').reshape(len(inputs),62)
            source=ttnn.from_torch(torch.from_numpy(packed),dtype=ttnn.uint32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            output=ttnn.from_torch(torch.zeros((len(inputs),2048),dtype=torch.uint32),dtype=ttnn.uint32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            grid=device.compute_with_storage_grid_size();n=min(grid.x*grid.y,120)
            coords=[ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(n)]
            cores=ttnn.CoreRangeSet([ttnn.CoreRange(p,p) for p in coords]);args=ttnn.RuntimeArgs()
            for index,p in enumerate(coords):args[p.x][p.y]=[source.buffer_address(),output.buffer_address(),index,n,len(inputs)]
            accessors=[v for tensor in (source,output) for v in ttnn.TensorAccessorArgs(tensor).get_compile_time_args()]
            kernel=ttnn.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels/mujoco_cbox_reader.cpp'),core_ranges=cores,
                compiler_include_paths=[str(ROOT/'tt_isaac/kernels')],compile_time_args=accessors,runtime_args=args,config=ttnn.ReaderConfigDescriptor())
            cb=ttnn.CBDescriptor(total_size=32768,core_ranges=cores,format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0,data_format=ttnn.uint32,page_size=4096)])
            program=ttnn.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[])
            report.update(state='running',cores=n,device_risc_software_fp64=True);write_json(path,report)
            start=time.perf_counter()
            with device_only(utils):ttnn.generic_op([source,output],program)
            ttnn.synchronize_device(device);elapsed=time.perf_counter()-start
            raw=ttnn.to_torch(output).numpy().copy();np.savez(d/'native-output.npz',packed=raw)
            actual=raw[:,2:1302].copy().view('float64').reshape(len(inputs),50,13);cases=[]
            for i,e in enumerate(expected):
                count=int(np.isfinite(e[:,0]).sum());n=int(raw[i,0]);error=float(abs(actual[i,:count]-e[:count]).max()) if count else 0.
                cases.append(dict(case=i,contacts=n,expected_contacts=count,max_error=error,passed=n==count and error<=5e-10))
            report.update(cases=cases,output_sha256=digest(d/'native-output.npz'),elapsed_including_jit_seconds=elapsed)
            if not all(r['passed'] for r in cases):raise AssertionError('Device C box detector differs from pinned C oracle')
            report.update(state='checked',passed=True,native_verified=True,physics_cpu_fallback=False)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','check','native']);args=parser.parse_args()
    {'prepare':prepare,'check':checked,'native':native}[args.mode]()
