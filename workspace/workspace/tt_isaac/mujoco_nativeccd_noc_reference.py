"""CPU-only proof of full raw CAD vertex addressing and cached transport.

Tests original C, the sealed contiguous port, abstracted direct loads and a
cached padded-DRAM transport emulator. No device or NoC execution is claimed.
"""
import ctypes
from pathlib import Path
import subprocess
import numpy as np

from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_nativeccd_box_reference import build_library

GROUPS=('g26','g27','g137')


def directory():return DATA/'decplm/mujoco-adaptive/nativeccd-noc-v1'


def sources():
    names=('mujoco_nativeccd_types.hpp','mujoco_nativeccd_definitions.hpp',
        'mujoco_nativeccd_device_port.hpp','mujoco_cbox_support.hpp',
        'mujoco_nativeccd_box_api.cpp','mujoco_nativeccd_noc_api.cpp',
        'mujoco_nativeccd_vertex_cache.hpp','mujoco_nativeccd_cached_host.cpp')
    paths=[Path(__file__),ROOT/'tt_isaac/mujoco_nativeccd_noc_build.py',
        ROOT/'tt_isaac/mujoco_nativeccd_box_reference.py',
        DATA/'decplm/scene-mjx.mjb',DATA/'decplm/runtime/schema.json',
        DATA/'decplm/runtime/initial.npz',*[ROOT/'tt_isaac/kernels'/n for n in names]]
    return {str(p):digest(p) for p in paths}


def prepare():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Require pinned independent original C3.3.2')
    folder=directory();folder.mkdir(parents=True,exist_ok=True)
    if (folder/'reference.json').exists():raise FileExistsError('Preserve vertex transport proof')
    root=DATA/'decplm';model=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'));data=mujoco.MjData(model)
    if model.opt.enableflags or model.opt.disableflags or model.opt.ccd_iterations!=50 or model.opt.ccd_tolerance!=1e-6:
        raise ValueError('Original CCD mode/iterations/tolerance required')
    base,contiguous,oracle=build_library(folder)
    for source,name in [('mujoco_nativeccd_noc_api.cpp','direct.so'),('mujoco_nativeccd_cached_host.cpp','cached.so')]:
        subprocess.run(['g++','-std=c++17','-O2','-ffp-contract=off','-fPIC','-shared',
            str(ROOT/'tt_isaac/kernels'/source),'-o',str(folder/name)],check=True)
    scalar=ctypes.POINTER(ctypes.c_double);integer=ctypes.POINTER(ctypes.c_int)
    single=ctypes.POINTER(ctypes.c_float);unsigned=ctypes.POINTER(ctypes.c_uint)
    direct_lib=ctypes.CDLL(str(folder/'direct.so'));direct=direct_lib.nativeccd_contacts
    direct.argtypes=contiguous.argtypes;direct.restype=ctypes.c_int
    cached_lib=ctypes.CDLL(str(folder/'cached.so'));cached=cached_lib.nativeccd_cached_contacts
    cached.argtypes=[scalar,integer,single,ctypes.c_uint,unsigned,integer,scalar,scalar,ctypes.c_void_p,ctypes.c_void_p];cached.restype=ctypes.c_int
    cached_lib.nativeccd_cache_bytes.restype=ctypes.c_uint
    cached_lib.nativeccd_cache_clear.argtypes=[ctypes.c_void_p]
    cache=ctypes.create_string_buffer(cached_lib.nativeccd_cache_bytes());cached_lib.nativeccd_cache_clear(cache)
    if len(cache)!=4096:raise ValueError('Keep the declared4KiB cache')
    workspaces=[ctypes.create_string_buffer(base.nativeccd_workspace_bytes()) for _ in range(3)]
    for workspace in workspaces:ctypes.memset(workspace,0xa5,len(workspace))
    # Preserve EVERY raw model vertex, including unused and non-hull vertices.
    vertices=np.zeros((len(model.mesh_vert),8),dtype='float32');vertices[:,:3]=model.mesh_vert
    np.testing.assert_array_equal(vertices[:,:3],model.mesh_vert)
    schema=read_json(root/'runtime/schema.json')
    with np.load(root/'runtime/initial.npz') as a:all_geom=a[str(schema['names']['contact.geom'])].copy()
    tables=[];packets=[];metadata=[]
    for group_id in GROUPS:
        group=next(g for g in schema['groups'] if g['id']==group_id)
        for first,second in all_geom[group['contact_start']:group['contact_stop']:group['slots_per_pair']]:
            first,second=int(first),int(second);local_vertices=[];graphs=[];starts=[]
            for geom in (first,second):
                if model.geom_type[geom] in (2,6):
                    local_vertices.append(np.empty((0,3),dtype='float32'));graphs.append(np.empty(0,dtype='int32'));starts.append(0);continue
                if model.geom_type[geom]!=7:raise ValueError('Unsupported fixture geometry')
                mesh=int(model.geom_dataid[geom]);start=int(model.mesh_vertadr[mesh]);count=int(model.mesh_vertnum[mesh]);starts.append(start)
                local_vertices.append(model.mesh_vert[start:start+count].copy())
                begin=int(model.mesh_graphadr[mesh]);end=int(model.mesh_graphadr[mesh+1]) if mesh+1<model.nmesh else len(model.mesh_graph)
                if begin<0 or end<=begin:raise ValueError('Full original graph required')
                graphs.append(model.mesh_graph[begin:end].copy())
            desc=np.array([model.geom_type[first],model.geom_type[second],len(local_vertices[0]),len(local_vertices[1]),len(graphs[0]),len(graphs[1]),50,0],dtype='int32')
            raw=np.concatenate(local_vertices).astype('float32').ravel();graph=np.concatenate(graphs).astype('int32');starts=np.array(starts,dtype='uint32')
            packet=np.zeros(8192,dtype='uint32');packet[:2]=[first,second];packet[2:10]=desc.view('uint32');packet[10:12]=starts
            if 16+len(graph)>8176:raise ValueError('Original graph exceeds metadata page')
            packet[16:16+len(graph)]=graph.view('uint32')
            constants=np.r_[model.geom_size[first].astype('float32').astype('float64'),model.geom_size[second].astype('float32').astype('float64'),0.,model.opt.ccd_tolerance]
            packet[8176:]=constants.view('uint32')
            tables.append((first,second,group_id,desc,raw,graph,starts));packets.append(packet)
            metadata.append(dict(group=group_id,pair=[first,second],raw_vertices=int(desc[2]+desc[3]),
                original_starts=starts.tolist(),graph_words=len(graph),contiguous_bytes=raw.nbytes+graph.nbytes+128))
    if len(tables)!=59:raise ValueError('Expected all59 CAD pairs')
    report=dict(state='running',passed=False,cpu_verified=False,native_verified=False,task_success=False,
        sources_sha256=sources(),recorded_sources_sha256={},cases=[],tables=metadata,
        cache_bytes=len(cache),workspace_bytes=len(workspaces[0]),all_model_raw_vertices=len(vertices),
        padded_vertex_bytes=vertices.nbytes,all_raw_vertices_preserved=True,
        maximum_error=0.,transport_reads=0,transport_hits=0,warning_cases=0,
        scope='CPU transport emulator only; original C/direct/cached parity; no hardware NoC, whole-scene or speed credit')
    original_sizes=model.geom_size.copy();inputs=[];indices=[];expected=[];actuals=[];counts=[];statistics=[];recorded=report['recorded_sources_sha256']
    def add(position,rotation,pair_id,kind,fp32):
        first,second,group,desc,raw,graph,starts=tables[pair_id]
        model.geom_size[:]=original_sizes.astype('float32').astype('float64') if fp32 else original_sizes
        data.geom_xpos[:]=position;data.geom_xmat[:]=rotation.reshape(-1,9)
        x=np.r_[position[first],rotation[first].ravel(),model.geom_size[first],position[second],rotation[second].ravel(),model.geom_size[second],0.,model.opt.ccd_tolerance].astype('float64')
        ref=np.full((50,13),np.nan);n=oracle(model._address,data._address,first,second,ref.ctypes.data_as(scalar))
        output=np.full((3,13),np.nan);stats=np.zeros((3,10));found=[]
        for i,function in enumerate((contiguous,direct)):
            found.append(function(x.ctypes.data_as(scalar),desc.ctypes.data_as(integer),raw.ctypes.data_as(single),graph.ctypes.data_as(integer),
                output[i].ctypes.data_as(scalar),stats[i].ctypes.data_as(scalar),workspaces[i]))
        found.append(cached(x.ctypes.data_as(scalar),desc.ctypes.data_as(integer),vertices.ctypes.data_as(single),len(vertices),starts.ctypes.data_as(unsigned),
            graph.ctypes.data_as(integer),output[2].ctypes.data_as(scalar),stats[2].ctypes.data_as(scalar),workspaces[2],cache))
        error=float(abs(output-ref[0]).max()) if n==1 and found==[1]*3 else 0. if n==0 and found==[0]*3 else None
        passed=n<=1 and found==[n]*3 and not stats[2,7] and (not n or bool(np.allclose(output,ref[0],rtol=5e-10,atol=5e-10)))
        row=dict(case=len(inputs),pair_index=pair_id,group=group,kind=kind,fp32_parameters=fp32,expected_contacts=n,
            contacts=found,maximum_error=error,warnings=stats[:,3].astype(int).tolist(),transport_reads=int(stats[2,8]),transport_hits=int(stats[2,9]),passed=passed)
        inputs.append(x);indices.append(pair_id);expected.append(ref[0]);actuals.append(output);counts.append(found);statistics.append(stats);report['cases'].append(row)
        report['maximum_error']=max(report['maximum_error'],error or 0.);report['transport_reads']+=int(stats[2,8]);report['transport_hits']+=int(stats[2,9]);report['warning_cases']+=int(np.any(stats[:,3]))
        if not passed:raise AssertionError('CAD vertex transport differs from original C: '+str(row))
    try:
        for step in (776,853,864,880,900,960,1000,1080):
            file=root/'rollouts/mujoco-policy-box-8bc17d02b0524731/physics'/f'step-{step:05d}.npz';recorded[str(file)]=digest(file)
            with np.load(file) as a:position=a['after_geom_xpos'].copy();rotation=a['after_geom_xmat'].copy()
            for fp32 in (False,True):
                for i in range(len(tables)):add(position,rotation,i,f'actual-native-geometry-{step}',fp32)
            print('CAD_TRANSPORT_ACTUAL',step,len(inputs),report['maximum_error'],flush=True)
        for group in GROUPS:
            for case in range(3):
                file=root/f'contacts/{group}/input-{case}.npz';recorded[str(file)]=digest(file)
                with np.load(file) as a:position=a['position'].copy();rotation=a['rotation'].copy()
                for i,table in enumerate(tables):
                    if table[2]==group:add(position,rotation,i,f'{group}-boundary-{case}',True)
        rng=np.random.default_rng(590137)
        for case in range(512):
            i=case%len(tables);first,second,*_=tables[i]
            position=np.zeros((model.ngeom,3));rotation=np.broadcast_to(np.eye(3),(model.ngeom,3,3)).copy()
            for geom in (first,second):
                quat=rng.normal(size=4);quat/=np.linalg.norm(quat);mujoco.mju_quat2Mat(rotation[geom].reshape(-1),quat)
            position[first]=rng.normal(size=3)*.1;delta=rng.normal(size=3);delta/=np.linalg.norm(delta)
            position[second]=position[first]+delta*float(model.geom_rbound[first]+model.geom_rbound[second])*rng.uniform(0,1.3)
            if case%2:position=position.astype('float32');rotation=rotation.astype('float32')
            add(position,rotation,i,f'seeded-random-{case}',True)
        if len(inputs)!=1633 or not report['transport_reads'] or not report['transport_hits']:raise ValueError('Incomplete transport coverage')
        np.savez(folder/'geometry.npz',packed=np.array(packets),vertices=vertices,pairs=np.array([(t[0],t[1]) for t in tables],dtype='int32'))
        np.savez(folder/'all-cases.npz',inputs=np.array(inputs),pair_indices=np.array(indices,dtype='int32'),expected=np.array(expected),
            actual=np.array(actuals),counts=np.array(counts),stats=np.array(statistics))
        files=('geometry.npz','all-cases.npz','portable.so','direct.so','cached.so','oracle.so','oracle.c')
        report.update(state='checked',passed=True,cpu_verified=True,outputs_sha256={name:digest(folder/name) for name in files},
            oracle_sources_sha256={str(ROOT/'.venv-mjx/lib/python3.12/site-packages/mujoco/libmujoco.so.3.3.2'):digest(ROOT/'.venv-mjx/lib/python3.12/site-packages/mujoco/libmujoco.so.3.3.2')})
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(folder/'reference.json',{**report,'checked_at':now()})
    print('CAD_TRANSPORT_CPU_PASS',len(inputs),report['maximum_error'],report['transport_reads'],report['transport_hits'],flush=True)
    return report


if __name__=='__main__':prepare()
