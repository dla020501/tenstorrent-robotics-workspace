"""Physical complete3-contact plane/mesh NoC fixture proof on chip0."""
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
from .mujoco_cplanemesh_reference import directory,sources as reference_sources
from .mujoco_nativeccd_noc_device import checked as checked_base,COMPILER


def sources():
    return {**reference_sources(),**{str(p):digest(p) for p in [Path(__file__),ROOT/'tt_isaac/mujoco_cplanemesh_audit.py',
        ROOT/'tt_isaac/kernels/mujoco_cplanemesh_reader.cpp',ROOT/'tt_isaac/kernels/mujoco_nativeccd_noc_transport.hpp',ROOT/'tt_isaac/generated_runtime.py']}}


def reference_checked():
    folder=directory();r=read_json(folder/'reference.json',{});a=read_json(folder/'audit.json',{})
    if not r.get('passed') or len(r.get('cases',[]))!=3640 or r.get('pairs')!=46 or r.get('sources_sha256')!=reference_sources() \
            or not all(closed(r.get(k)) for k in ('recorded_sources_sha256','oracle_sources_sha256')) \
            or not closed({str(folder/n):sha for n,sha in r.get('outputs_sha256',{}).items()}) \
            or not a.get('passed') or a.get('reference_sha256')!=digest(folder/'reference.json') or a.get('auditor_sha256')!=digest(ROOT/'tt_isaac/mujoco_cplanemesh_audit.py'):
        raise ValueError('Complete independent original plane/mesh packet/reference proof required')
    return r


def prepare():
    reference_checked();base=checked_base();folder=directory()
    if (folder/'fixture-contract.json').exists():raise FileExistsError('Preserve plane/mesh packed fixture build')
    original=ROOT/'tt_isaac/kernels/mujoco_nativeccd_noc_reader.cpp';target=ROOT/'tt_isaac/kernels/mujoco_cplanemesh_reader.cpp';text=original.read_text()
    replacements={'#include "mujoco_nativeccd_noc_api.cpp"':'#include "mujoco_cplanemesh_api.cpp"','pair=raw[64]':'pair=raw[66]',
        'j<32;j++)output[j]=0':'j<64;j++)output[j]=0','int n=nativeccd_contacts(':'int n=cplanemesh_contacts(',
        'output+1,output+14':'output+1,output+40','output[21]=context.invalid;output[22]=context.reads;output[23]=context.hits;':'output[47]=context.invalid;output[48]=context.reads;output[49]=context.hits;'}
    for before,after in replacements.items():
        if text.count(before)!=1:raise ValueError('Sealed NoC packed entry changed: '+before)
        text=text.replace(before,after,1)
    target.write_text(text);cmd=base['kernels']['packed']['command'].copy()
    cmd[cmd.index('-c')+1]=str(target);cmd[cmd.index('-o')+1]=str(folder/'fixture-bh.o');cmd[cmd.index('-MF')+1]=str(folder/'fixture-bh.d')
    offset=next(i for i,x in enumerate(cmd) if x.startswith('-DKERNEL_COMPILE_TIME_ARGS='));cmd[offset]=cmd[offset].removesuffix('2,256')+'2,512'
    result=subprocess.run(cmd,capture_output=True,text=True);(folder/'fixture-compile.log').write_text(result.stdout+result.stderr)
    if result.returncode:raise RuntimeError('Plane/mesh packed real-header NoC compile failed')
    frames=[]
    for line in (folder/'fixture-bh.su').read_text().splitlines():
        function,amount,kind=line.split('\t');frames.append(dict(function=function,bytes=int(amount),kind=kind))
    total=sum(row['bytes'] for row in frames)
    if not 0<total<=6144 or any(row['kind']!='static' for row in frames):raise ValueError('Plane/mesh packed stack budget exceeded')
    dependencies=shlex.split((folder/'fixture-bh.d').read_text().replace('\\\n',' ').split(':',1)[1])
    c=dict(passed=True,sources_sha256=sources(),reference_sha256=digest(folder/'reference.json'),audit_sha256=digest(folder/'audit.json'),
        command=cmd,compiler_sha256=digest(COMPILER),header_dependencies_sha256={p:digest(p) for p in dependencies},frames=frames,all_emitted_frame_sum_bytes=total,
        outputs_sha256={n:digest(folder/n) for n in ('fixture-bh.o','fixture-bh.d','fixture-bh.su','fixture-compile.log')},cases=3640,pairs=46,
        full_contact_capacity=3,output_doubles=64,scope='Packed original3-contact plane/mesh real-header RISC object proof; physical device separate',native_verified=False,task_success=False,checked_at=now())
    write_json(folder/'fixture-contract.json',c);print('PLANE_MESH_FIXTURE_PREPARED',total,flush=True);return c


def checked():
    reference_checked();folder=directory();c=read_json(folder/'fixture-contract.json',{})
    if not c.get('passed') or c.get('sources_sha256')!=sources() or c.get('reference_sha256')!=digest(folder/'reference.json') \
            or c.get('audit_sha256')!=digest(folder/'audit.json') or c.get('compiler_sha256')!=digest(COMPILER) \
            or not closed(c.get('header_dependencies_sha256')) or not closed({str(folder/n):sha for n,sha in c.get('outputs_sha256',{}).items()}):
        raise ValueError('Plane/mesh fixture source/build closure failed')
    return c


def native():
    c=checked();folder=directory();path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve plane/mesh native fixture attempt')
    os.environ['TT_VISIBLE_DEVICES']='0';device=None
    report=dict(state='initializing',pid=os.getpid(),passed=False,cases=[],contract_sha256=digest(folder/'fixture-contract.json'),sources_sha256=sources(),
        device=0,native_verified=False,connected_physics_verified=False,speedup_verified=False,task_success=False,physics_cpu_fallback=False,
        scope='Packed original3-contact plane/mesh fixtures only; native geometry bridge and full physics separate',started_at=now())
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            write_json(path,report)
            import torch,ttnn
            from .generated_runtime import device_only
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            if device.arch()!=ttnn.Arch.BLACKHOLE:raise ValueError('Pinned Blackhole required')
            with np.load(folder/'all-cases.npz') as a:inputs=a['inputs'].copy();indices=a['pair_indices'].copy();expected=a['expected'].copy();counts=a['counts'][:,0].copy()
            with np.load(folder/'geometry.npz') as a:metadata=a['packed'].reshape(-1,2048).copy();vertices=a['vertices'].copy()
            packed=np.zeros((len(inputs),96),dtype='uint32');packed[:,:66]=inputs.view('uint32').reshape(-1,66);packed[:,66]=indices
            def upload(x):return ttnn.from_torch(torch.from_numpy(x.copy()),dtype=ttnn.uint32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            source=upload(packed);meta=upload(metadata);vertex=upload(vertices.view('uint32'));output=upload(np.zeros((len(inputs),128),dtype='uint32'));tensors=[source,meta,vertex,output]
            grid=device.compute_with_storage_grid_size();n=min(grid.x*grid.y,120);coords=[ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(n)];cores=ttnn.CoreRangeSet([ttnn.CoreRange(p,p) for p in coords]);args=ttnn.RuntimeArgs()
            for i,p in enumerate(coords):args[p.x][p.y]=[t.buffer_address() for t in tensors]+[i,n,len(inputs),len(vertices)]
            accessors=[v for t in tensors for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
            kernel=ttnn.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels/mujoco_cplanemesh_reader.cpp'),core_ranges=cores,compiler_include_paths=[str(ROOT/'tt_isaac/kernels')],compile_time_args=accessors,runtime_args=args,config=ttnn.ReaderConfigDescriptor())
            cb=ttnn.CBDescriptor(total_size=262144,core_ranges=cores,format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0,data_format=ttnn.uint32,page_size=4096)])
            report.update(state='running',cores=n,cases_expected=len(inputs),actual_accessor_compile_args=accessors,device_risc_software_fp64=True);write_json(path,report);start=time.perf_counter()
            with device_only(utils):ttnn.generic_op(tensors,ttnn.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
            ttnn.synchronize_device(device);elapsed=time.perf_counter()-start;raw=ttnn.to_torch(output).numpy().copy();np.savez(folder/'native-output.npz',packed=raw)
            values=raw.copy().view('float64').reshape(len(inputs),64);rows=[]
            for i,(value,reference,count) in enumerate(zip(values,expected,counts,strict=True)):
                count=int(count);actual=value[1:40].reshape(3,13);stats=value[40:50];error=float(abs(actual[:count]-reference[:count]).max()) if count else 0.
                passed=bool(value[0]==count and (not count or np.allclose(actual[:count],reference[:count],rtol=5e-10,atol=5e-10)) and np.isfinite(stats).all() and stats[3]==stats[7]==0 and 0<stats[6]<=114688)
                rows.append(dict(case=i,contacts=int(value[0]),expected_contacts=count,maximum_error=error,stats=stats.tolist(),passed=passed))
            report.update(cases=rows,maximum_error=max(row['maximum_error'] for row in rows),output_sha256=digest(folder/'native-output.npz'),transport_reads=int(values[:,48].sum()),transport_hits=int(values[:,49].sum()),elapsed_including_jit_seconds=elapsed)
            if not all(row['passed'] for row in rows) or report['transport_reads']<=0:raise AssertionError('Physical plane/mesh NoC differs from original C')
            report.update(state='checked',passed=True,native_verified=True);print('PLANE_MESH_NATIVE_PASS',len(rows),report['maximum_error'],elapsed,flush=True)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','check','native']);args=p.parse_args();{'prepare':prepare,'check':checked,'native':native}[args.mode]()
