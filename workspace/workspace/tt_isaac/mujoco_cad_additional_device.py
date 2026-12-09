"""Bounded-stack build and physical chip0 proof of all additional CAD groups."""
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
from .mujoco_cad_additional_reference import directory,sources as reference_sources
from .mujoco_nativeccd_noc_device import checked as checked_base,COMPILER


def sources():
    paths=[Path(__file__),ROOT/'tt_isaac/mujoco_cad_additional_audit.py',ROOT/'tt_isaac/generated_runtime.py',
        ROOT/'tt_isaac/kernels/mujoco_cad_additional_reader.cpp',ROOT/'tt_isaac/kernels/mujoco_cad_additional_geometry_reader.cpp',
        ROOT/'tt_isaac/kernels/mujoco_nativeccd_noc_transport.hpp']
    return {**reference_sources(),**{str(p):digest(p) for p in paths}}


def checked_reference():
    folder=directory();r=read_json(folder/'reference.json',{});a=read_json(folder/'audit.json',{})
    if not r.get('passed') or len(r.get('cases',[]))!=18780 or len(r.get('tables',[]))!=379 or r.get('sources_sha256')!=reference_sources() \
            or not closed(r.get('recorded_sources_sha256')) or not closed(r.get('oracle_sources_sha256')) \
            or not closed({str(folder/n):sha for n,sha in r.get('outputs_sha256',{}).items()}) \
            or not a.get('passed') or not a.get('packet_abi_replayed') or a.get('reference_sha256')!=digest(folder/'reference.json') \
            or a.get('auditor_sha256')!=digest(ROOT/'tt_isaac/mujoco_cad_additional_audit.py'):
        raise ValueError('Complete independent additional CAD contact/reference packet proof required')
    return r


def prepare():
    checked_reference();base=checked_base();folder=directory()
    if (folder/'device-contract.json').exists():raise FileExistsError('Preserve additional CAD device build')
    kernels={};deps={};outputs={};transforms={}
    for kind,before,after in [('packed','mujoco_nativeccd_noc_reader.cpp','mujoco_cad_additional_reader.cpp'),
        ('geometry','mujoco_nativeccd_noc_geometry_reader.cpp','mujoco_cad_additional_geometry_reader.cpp')]:
        original=ROOT/'tt_isaac/kernels'/before;target=ROOT/'tt_isaac/kernels'/after;text=original.read_text()
        for old,new in [('#include "mujoco_nativeccd_noc_api.cpp"','#include "mujoco_cad_contacts_api.cpp"'),('int n=nativeccd_contacts(','int n=cad_contacts(')]:
            if text.count(old)!=1:raise ValueError('Sealed NoC template changed')
            text=text.replace(old,new,1)
        target.write_text(text);transforms[kind]=dict(base_sha256=digest(original),output_sha256=digest(target))
        cmd=base['kernels'][kind]['command'].copy();cmd[cmd.index('-c')+1]=str(target);cmd[cmd.index('-o')+1]=str(folder/f'{kind}-bh.o');cmd[cmd.index('-MF')+1]=str(folder/f'{kind}-bh.d')
        result=subprocess.run(cmd,capture_output=True,text=True);(folder/f'{kind}-compile.log').write_text(result.stdout+result.stderr)
        if result.returncode:raise RuntimeError('Additional CAD real-header NoC compile failed: '+kind)
        frames=[]
        for line in (folder/f'{kind}-bh.su').read_text().splitlines():
            name,amount,usage=line.split('\t');frames.append(dict(function=name,bytes=int(amount),kind=usage))
        total=sum(row['bytes'] for row in frames)
        if not 0<total<=6144 or any(row['kind']!='static' for row in frames):raise ValueError('Additional CAD scalar stack budget exceeded')
        for p in shlex.split((folder/f'{kind}-bh.d').read_text().replace('\\\n',' ').split(':',1)[1]):deps[p]=digest(p)
        kernels[kind]=dict(passed=True,command=cmd,all_emitted_frame_sum_bytes=total,frames=frames,linked=False)
        for name in [f'{kind}-bh.{suffix}' for suffix in ('o','d','su')]+[f'{kind}-compile.log']:outputs[name]=digest(folder/name)
    c=dict(passed=True,state='prepared',sources_sha256=sources(),reference_sha256=digest(folder/'reference.json'),audit_sha256=digest(folder/'audit.json'),
        header_dependencies_sha256=deps,compiler_sha256=digest(COMPILER),outputs_sha256=outputs,kernels=kernels,transforms=transforms,cases=18780,pairs=379,
        native_verified=False,connected_physics_verified=False,task_success=False,scope='Actual additional CAD NoC kernel RISC object builds; hardware fixture and continuous full scene separate',checked_at=now())
    write_json(folder/'device-contract.json',c);print('ADDITIONAL_CAD_PREPARED',{k:v['all_emitted_frame_sum_bytes'] for k,v in kernels.items()},flush=True);return c


def checked():
    checked_reference();folder=directory();c=read_json(folder/'device-contract.json',{})
    if not c.get('passed') or c.get('sources_sha256')!=sources() or c.get('reference_sha256')!=digest(folder/'reference.json') \
            or c.get('audit_sha256')!=digest(folder/'audit.json') or not closed(c.get('header_dependencies_sha256')) \
            or not closed({str(folder/n):sha for n,sha in c.get('outputs_sha256',{}).items()}) or c.get('compiler_sha256')!=digest(COMPILER):
        raise ValueError('Additional CAD device source/build closure failed')
    return c


def native():
    c=checked();folder=directory();path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve additional CAD physical attempt')
    os.environ['TT_VISIBLE_DEVICES']='0';device=None
    report=dict(state='initializing',pid=os.getpid(),passed=False,cases=[],contract_sha256=digest(folder/'device-contract.json'),sources_sha256=sources(),
        device=0,native_verified=False,connected_physics_verified=False,task_success=False,physics_cpu_fallback=False,scope='Packed additional CAD detector fixtures only; no whole physics or speed credit',started_at=now())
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
            with np.load(folder/'geometry.npz') as a:geometry=a['packed'].reshape(-1,2048).copy();vertices=a['vertices'].copy()
            packed=np.zeros((len(inputs),96),dtype='uint32');packed[:,:64]=inputs.view('uint32').reshape(-1,64);packed[:,64]=indices
            def upload(x):return ttnn.from_torch(torch.from_numpy(x.copy()),dtype=ttnn.uint32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            source=upload(packed);metadata=upload(geometry);vertex=upload(vertices.view('uint32'));output=upload(np.zeros((len(inputs),64),dtype='uint32'));tensors=[source,metadata,vertex,output]
            grid=device.compute_with_storage_grid_size();n=min(grid.x*grid.y,120);coords=[ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(n)];cores=ttnn.CoreRangeSet([ttnn.CoreRange(p,p) for p in coords]);args=ttnn.RuntimeArgs()
            for i,p in enumerate(coords):args[p.x][p.y]=[t.buffer_address() for t in tensors]+[i,n,len(inputs),len(vertices)]
            accessors=[v for t in tensors for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
            kernel=ttnn.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels/mujoco_cad_additional_reader.cpp'),core_ranges=cores,
                compiler_include_paths=[str(ROOT/'tt_isaac/kernels')],compile_time_args=accessors,runtime_args=args,config=ttnn.ReaderConfigDescriptor())
            cb=ttnn.CBDescriptor(total_size=262144,core_ranges=cores,format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0,data_format=ttnn.uint32,page_size=4096)])
            report.update(state='running',cores=n,cases_expected=len(inputs),actual_accessor_compile_args=accessors,device_risc_software_fp64=True);write_json(path,report)
            start=time.perf_counter()
            with device_only(utils):ttnn.generic_op(tensors,ttnn.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
            ttnn.synchronize_device(device);elapsed=time.perf_counter()-start;raw=ttnn.to_torch(output).numpy().copy();np.savez(folder/'native-output.npz',packed=raw)
            values=raw.copy().view('float64').reshape(len(inputs),32);rows=[]
            for i,(value,reference,count) in enumerate(zip(values,expected,counts,strict=True)):
                count=int(count);stats=value[14:24];error=float(abs(value[1:14]-reference).max()) if count else 0.
                passed=bool(value[0]==count and (not count or np.allclose(value[1:14],reference,rtol=5e-10,atol=5e-10)) and np.isfinite(stats).all() and stats[3]==stats[7]==0 and 0<stats[6]<=114688)
                rows.append(dict(case=i,passed=passed,contacts=int(value[0]),expected_contacts=count,maximum_error=error,stats=stats.tolist()))
            report.update(cases=rows,maximum_error=max(row['maximum_error'] for row in rows),output_sha256=digest(folder/'native-output.npz'),transport_reads=int(values[:,22].sum()),transport_hits=int(values[:,23].sum()),elapsed_including_jit_seconds=elapsed)
            if not all(row['passed'] for row in rows) or report['transport_reads']<=0:raise AssertionError('Additional CAD physical detector differs from original C')
            report.update(state='checked',passed=True,native_verified=True);print('ADDITIONAL_CAD_NATIVE_PASS',len(rows),report['maximum_error'],elapsed,flush=True)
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
