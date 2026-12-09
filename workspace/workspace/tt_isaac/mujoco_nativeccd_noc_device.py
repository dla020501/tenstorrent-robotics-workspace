"""Offline real-header NoC compile, then exclusively queued chip0 CCD replay.

Packed original C fixtures prove the device detector only. Whole-scene direct
geometry, dynamics and speed require separate subsequent proofs.
"""
import argparse
import fcntl
import importlib.util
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
from .mujoco_nativeccd_noc_reference import directory,sources as reference_sources

COMPILER=Path('/opt/tenstorrent/sfpi/compiler/bin/riscv-tt-elf-g++')
KERNELS={'packed':'mujoco_nativeccd_noc_reader.cpp','geometry':'mujoco_nativeccd_noc_geometry_reader.cpp'}


def sources():
    return {**reference_sources(),**{str(p):digest(p) for p in [Path(__file__),
        ROOT/'tt_isaac/mujoco_nativeccd_noc_audit.py',ROOT/'tt_isaac/generated_runtime.py',
        ROOT/'tt_isaac/kernels/mujoco_nativeccd_noc_transport.hpp',
        *[ROOT/'tt_isaac/kernels'/n for n in KERNELS.values()]]}}


def reference_checked():
    folder=directory();r=read_json(folder/'reference.json',{});a=read_json(folder/'audit.json',{})
    if not r.get('passed') or not r.get('cpu_verified') or len(r.get('cases',[]))!=1633 or len(r.get('tables',[]))!=59 \
            or r.get('sources_sha256')!=reference_sources() or not all(c.get('passed') for c in r['cases']) \
            or not all(closed(r.get(k)) for k in ('recorded_sources_sha256','oracle_sources_sha256')) \
            or not a.get('passed') or not a.get('packet_abi_replayed') or not a.get('all_raw_vertices_preserved') \
            or a.get('reference_sha256')!=digest(folder/'reference.json') \
            or a.get('auditor_sha256')!=digest(ROOT/'tt_isaac/mujoco_nativeccd_noc_audit.py'):
        raise ValueError('Require complete current original C/packet replay proof')
    if not closed({str(folder/n):sha for n,sha in r['outputs_sha256'].items()}):raise ValueError('CPU transport output changed')
    return r


def prepare():
    r=reference_checked();folder=directory();path=folder/'device-contract.json'
    if path.exists():raise FileExistsError('Preserve NoC device contract')
    package=Path(importlib.util.find_spec('ttnn').origin).parent;metal=package/'tt_metal'
    includes=[package,metal/'api',metal/'hw/inc',metal/'hw/inc/internal',metal/'hw/inc/internal/tt-1xx',
        metal/'hw/inc/internal/tt-1xx/blackhole',metal/'hw/inc/internal/tt-1xx/blackhole/noc',
        metal/'hostdevcommon/api',metal/'hw/firmware/src/tt-1xx',metal,
        metal/'hw/ckernels/blackhole/metal/llk_io',metal/'tt-llk/tt_llk_blackhole/common/inc',
        metal/'tt-llk/tt_llk_blackhole/llk_lib',ROOT/'tt_isaac/kernels']
    common=[str(COMPILER),'-mcpu=tt-bh','-mabi=ilp32','-std=c++17','-Os','-ffp-contract=off',
        '-fno-exceptions','-fno-rtti','-fstack-usage','-ffunction-sections','-fdata-sections',
        '-DKERNEL_BUILD','-DCOMPILE_FOR_NCRISC','-DARCH_BLACKHOLE','-DTENSIX_FIRMWARE',
        '-DNOC_INDEX=1','-DNOC_MODE=0','-DPROCESSOR_INDEX=1','-DPROGRAMMABLE_CORE_TYPE=0',
        '-DNUM_DRAM_BANKS=8','-DNUM_L1_BANKS=120','-DLOG_BASE_2_OF_NUM_DRAM_BANKS=3',
        '-DLOG_BASE_2_OF_NUM_L1_BANKS=7','-DPCIE_NOC_X=2','-DPCIE_NOC_Y=0',
        '-include','internal/risc_attribs.h','-include','risc_common.h',*[f'-I{p}' for p in includes]]
    # Representative interleaved DRAM accessor CTAs, including BH64-byte
    # alignment. Actual physical JIT always derives CTAs/banking from tensors.
    sizes={'packed':[384,8192,64,256],'geometry':[64,64,8192,64,64,64,192,64]}
    builds={};external={};artifacts={}
    for kind,kernel in KERNELS.items():
        cta=','.join(str(v) for size in sizes[kind] for v in (2,size))
        cmd=common+['-DKERNEL_COMPILE_TIME_ARGS='+cta,'-MMD','-MF',str(folder/f'{kind}-bh.d'),
            '-c',str(ROOT/'tt_isaac/kernels'/kernel),'-o',str(folder/f'{kind}-bh.o')]
        result=subprocess.run(cmd,capture_output=True,text=True)
        (folder/f'{kind}-compile.log').write_text(result.stdout+result.stderr)
        if result.returncode:raise RuntimeError('Real-header NoC cross compile failed: '+kind)
        stack=[]
        for line in (folder/f'{kind}-bh.su').read_text().splitlines():
            function,amount,usage=line.split('\t');stack.append(dict(function=function,bytes=int(amount),kind=usage))
        total=sum(row['bytes'] for row in stack)
        if not 0<total<=6144 or any(row['kind']!='static' for row in stack):raise ValueError('NoC kernel static stack budget exceeded')
        deps=(folder/f'{kind}-bh.d').read_text().replace('\\\n',' ').split(':',1)[1]
        for name in shlex.split(deps):external[name]=digest(name)
        names=[f'{kind}-bh.{suffix}' for suffix in ('o','d','su')]+[f'{kind}-compile.log']
        for name in names:artifacts[name]=digest(folder/name)
        builds[kind]=dict(passed=True,command=cmd,all_emitted_frame_sum_bytes=total,frames=stack,linked=False)
    c=dict(state='prepared',passed=True,sources_sha256=sources(),reference_sha256=digest(folder/'reference.json'),
        audit_sha256=digest(folder/'audit.json'),outputs_sha256=artifacts,header_dependencies_sha256=external,
        compiler_sha256=digest(COMPILER),kernels=builds,workspace_capacity_bytes=114688,cache_bytes=4096,
        per_core_cb_bytes=262144,cases=1633,pairs=59,all_model_raw_vertices=r['all_model_raw_vertices'],
        native_verified=False,connected_physics_verified=False,speedup_verified=False,task_success=False,
        scope='Actual NoC source/installed Metal header RISC object compilation only; representative DRAM CTAs; physical JIT/link/execution pending',checked_at=now())
    write_json(path,c);print('NOC_DEVICE_PREPARED',{k:b['all_emitted_frame_sum_bytes'] for k,b in builds.items()},flush=True);return c


def checked():
    reference_checked();folder=directory();c=read_json(folder/'device-contract.json',{})
    if not c.get('passed') or c.get('sources_sha256')!=sources() or c.get('reference_sha256')!=digest(folder/'reference.json') \
            or c.get('audit_sha256')!=digest(folder/'audit.json') or c.get('compiler_sha256')!=digest(COMPILER) \
            or not closed(c.get('header_dependencies_sha256')) \
            or not closed({str(folder/n):sha for n,sha in c.get('outputs_sha256',{}).items()}):
        raise ValueError('NoC offline compile/source closure failed')
    if set(c.get('kernels',{}))!={'packed','geometry'} or not all(b.get('passed') and 0<b.get('all_emitted_frame_sum_bytes',0)<=6144 for b in c['kernels'].values()):
        raise ValueError('Complete bounded-stack NoC compile proof required')
    return c


def native(wait=False):
    c=checked();folder=directory();path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve physical NoC attempt')
    os.environ['TT_VISIBLE_DEVICES']='0';device=None
    report=dict(state='waiting-for-device' if wait else 'initializing',pid=os.getpid(),passed=False,
        contract_sha256=digest(folder/'device-contract.json'),sources_sha256=sources(),device=0,
        native_verified=False,connected_physics_verified=False,speedup_verified=False,task_success=False,
        physics_cpu_fallback=False,cases=[],scope='Original packed CAD CCD fixtures on chip0; scene and speed separate',started_at=now())
    with device_lock_path().open('a+') as lock:
        try:
            write_json(path,report)
            fcntl.flock(lock,fcntl.LOCK_EX|(0 if wait else fcntl.LOCK_NB))
            checked();report.update(state='initializing',device_lock_acquired_at=now());write_json(path,report)
            import torch,ttnn
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            from .generated_runtime import device_only
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            if device.arch()!=ttnn.Arch.BLACKHOLE:raise ValueError('Pinned Blackhole build required')
            with np.load(folder/'all-cases.npz') as a:inputs=a['inputs'].copy();indices=a['pair_indices'].copy();expected=a['expected'].copy();counts=a['counts'][:,0].copy()
            with np.load(folder/'geometry.npz') as a:metadata=a['packed'].reshape(-1,2048).copy();vertices=a['vertices'].copy()
            packed=np.zeros((len(inputs),96),dtype='uint32');packed[:,:64]=inputs.view('uint32').reshape(len(inputs),64);packed[:,64]=indices
            def upload(a):return ttnn.from_torch(torch.from_numpy(a.copy()),dtype=ttnn.uint32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            source=upload(packed);meta=upload(metadata);vertex=upload(vertices.view('uint32'));output=upload(np.zeros((len(inputs),64),dtype='uint32'))
            tensors=[source,meta,vertex,output];grid=device.compute_with_storage_grid_size();n=min(grid.x*grid.y,120)
            coords=[ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(n)];cores=ttnn.CoreRangeSet([ttnn.CoreRange(p,p) for p in coords]);args=ttnn.RuntimeArgs()
            for i,p in enumerate(coords):args[p.x][p.y]=[t.buffer_address() for t in tensors]+[i,n,len(inputs),len(vertices)]
            accessors=[v for t in tensors for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
            kernel=ttnn.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels'/KERNELS['packed']),core_ranges=cores,
                compiler_include_paths=[str(ROOT/'tt_isaac/kernels')],compile_time_args=accessors,runtime_args=args,config=ttnn.ReaderConfigDescriptor())
            cb=ttnn.CBDescriptor(total_size=262144,core_ranges=cores,format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0,data_format=ttnn.uint32,page_size=4096)])
            report.update(state='running',cores=n,cases_expected=len(inputs),all_model_raw_vertices=len(vertices),actual_accessor_compile_args=accessors,
                device_risc_software_fp64=True);write_json(path,report)
            start=time.perf_counter()
            with device_only(utils):ttnn.generic_op(tensors,ttnn.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
            ttnn.synchronize_device(device);elapsed=time.perf_counter()-start
            raw=ttnn.to_torch(output).numpy().copy();np.savez(folder/'native-output.npz',packed=raw)
            values=raw.copy().view('float64').reshape(len(inputs),32);rows=[]
            for i,(value,ref,count) in enumerate(zip(values,expected,counts,strict=True)):
                actual=value[1:14];stats=value[14:24];count=int(count)
                error=float(abs(actual-ref).max()) if count else 0.
                passed=bool(value[0]==count and (not count or np.allclose(actual,ref,rtol=5e-10,atol=5e-10))
                    and np.isfinite(stats).all() and stats[3]==0 and stats[7]==0 and 0<stats[6]<=114688 and stats[8]>=0 and stats[9]>=0)
                rows.append(dict(case=i,contacts=int(value[0]),expected_contacts=count,maximum_error=error,stats=stats.tolist(),passed=passed))
            report.update(cases=rows,output_sha256=digest(folder/'native-output.npz'),elapsed_including_jit_seconds=elapsed,
                maximum_error=max(v['maximum_error'] for v in rows),transport_reads=int(values[:,22].sum()),transport_hits=int(values[:,23].sum()))
            if not all(row['passed'] for row in rows) or report['transport_reads']<=0 or report['transport_hits']<=0:
                raise AssertionError('Physical NoC CCD differs from original C')
            report.update(state='checked',passed=True,native_verified=True)
            print('NOC_NATIVE_PASS',len(rows),report['maximum_error'],elapsed,flush=True)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','check','native']);p.add_argument('--wait',action='store_true');args=p.parse_args()
    {'prepare':prepare,'check':checked,'native':lambda:native(args.wait)}[args.mode]()
