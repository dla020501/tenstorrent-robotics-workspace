"""Independent pinned-model packet reconstruction and plane/mesh C replay."""
import ctypes
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_cplanemesh_reference import directory


def audit():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned independent original C required')
    folder=directory();r=read_json(folder/'reference.json',{})
    if (folder/'audit.json').exists():raise FileExistsError('Preserve plane/mesh audit')
    if not r.get('passed') or len(r.get('cases',[]))!=3640 or r.get('pairs')!=46 or r.get('warning_cases')!=0:raise ValueError('Complete plane/mesh producer proof required')
    for key in ('sources_sha256','recorded_sources_sha256','oracle_sources_sha256'):
        if not closed(r.get(key)):raise ValueError('Plane/mesh source closure failed')
    if not closed({str(folder/n):sha for n,sha in r['outputs_sha256'].items()}):raise ValueError('Plane/mesh output closure failed')
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));data=mujoco.MjData(model)
    with np.load(folder/'geometry.npz') as a:packets=a['packed'].copy();vertices=a['vertices'].copy();pairs=a['pairs'].copy()
    with np.load(folder/'all-cases.npz') as a:arrays={k:a[k].copy() for k in a.files}
    np.testing.assert_array_equal(vertices[:,:3],model.mesh_vert);np.testing.assert_array_equal(vertices[:,3:],0.)
    schema=read_json(DATA/'decplm/runtime/schema.json')
    with np.load(DATA/'decplm/runtime/initial.npz') as a:all_pairs=a[str(schema['names']['contact.geom'])].copy()
    expected_pairs=np.concatenate([all_pairs[g['contact_start']:g['contact_stop']:g['slots_per_pair']] for g in schema['groups'] if g['types']==[0,7]])
    np.testing.assert_array_equal(pairs,expected_pairs)
    if packets.shape!=(46,8192) or vertices.shape!=(len(model.mesh_vert),8):raise ValueError('Full original raw model table required')
    for packet,pair in zip(packets,pairs,strict=True):
        np.testing.assert_array_equal(packet[:2],pair);second=int(pair[1]);mesh=int(model.geom_dataid[second]);begin=int(model.mesh_graphadr[mesh]);end=int(model.mesh_graphadr[mesh+1]) if mesh+1<model.nmesh else len(model.mesh_graph)
        graph=model.mesh_graph[begin:end];expected=[0,7,0,int(model.mesh_vertnum[mesh]),0,len(graph),50,0]
        np.testing.assert_array_equal(packet[2:10].view('int32'),expected);np.testing.assert_array_equal(packet[10:12],[0,model.mesh_vertadr[mesh]])
        np.testing.assert_array_equal(packet[12:16],0);np.testing.assert_array_equal(packet[16:16+len(graph)].view('int32'),graph)
        np.testing.assert_array_equal(packet[16+len(graph):8174],0.)
        np.testing.assert_array_equal(packet[8174:].view('float64'),np.r_[model.geom_size[pair].astype('float32').astype('float64').ravel(),0.,model.opt.ccd_tolerance,model.geom_rbound[second]])
    shape={'inputs':(3640,33),'pair_indices':(3640,),'expected':(3640,3,13),'actual':(3640,2,3,13),'counts':(3640,2),'stats':(3640,2,10)}
    if {k:v.shape for k,v in arrays.items()}!=shape:raise ValueError('Incomplete plane/mesh replay arrays')
    scalar=ctypes.POINTER(ctypes.c_double);integer=ctypes.POINTER(ctypes.c_int);single=ctypes.POINTER(ctypes.c_float)
    oracle=ctypes.CDLL(str(folder/'oracle.so')).plane_oracle;oracle.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,scalar];oracle.restype=ctypes.c_int
    lib=ctypes.CDLL(str(folder/'cached.so'));lib.nativeccd_workspace_bytes.restype=ctypes.c_uint;lib.cplanemesh_cache_clear.argtypes=[ctypes.c_void_p]
    function=lib.cplanemesh_cached_contacts;function.argtypes=[scalar,integer,single,ctypes.c_uint,ctypes.c_uint,integer,scalar,scalar,ctypes.c_void_p,ctypes.c_void_p];function.restype=ctypes.c_int
    workspace=ctypes.create_string_buffer(lib.nativeccd_workspace_bytes());cache=ctypes.create_string_buffer(4096);lib.cplanemesh_cache_clear(cache)
    maximum=0.;reads=0;hits=0;contact_counts=set();observed={}
    for i,x in enumerate(arrays['inputs']):
        pair_id=int(arrays['pair_indices'][i]);row=r['cases'][i]
        if not 0<=pair_id<46 or row.get('case')!=i or row.get('pair_index')!=pair_id or not row.get('passed'):raise ValueError('Case coverage/index failure')
        packet=packets[pair_id];first,second=map(int,pairs[pair_id]);descriptor=packet[2:10].view('int32');graph=packet[16:16+int(descriptor[5])].view('int32')
        for j,g in enumerate((first,second)):
            data.geom_xpos[g]=x[j*15:j*15+3];data.geom_xmat[g]=x[j*15+3:j*15+12]
        if not np.isfinite(x).all() or x[30]!=0 or x[32]!=model.geom_rbound[second]:raise ValueError('Changed physical parameters/nonfinite input')
        ref=np.full((50,13),np.nan);n=oracle(model._address,data._address,first,second,ref.ctypes.data_as(scalar))
        output=np.full((3,13),np.nan);stats=np.zeros(10)
        count=function(x.ctypes.data_as(scalar),descriptor.ctypes.data_as(integer),vertices.ctypes.data_as(single),len(vertices),int(packet[11]),graph.ctypes.data_as(integer),output.ctypes.data_as(scalar),stats.ctypes.data_as(scalar),workspace,cache)
        if n not in range(4) or count!=n or row['contacts']!=[n,n] or row['expected_contacts']!=n or stats[7] or stats[3] or np.any(arrays['counts'][i]!=n):raise AssertionError('Plane/mesh contact count or addressing mismatch')
        if n:
            for value in (arrays['expected'][i,:n],*arrays['actual'][i,:,:n],output[:n]):
                np.testing.assert_allclose(value,ref[:n],rtol=5e-10,atol=5e-10);maximum=max(maximum,float(abs(value-ref[:n]).max()))
        reads+=int(stats[8]);hits+=int(stats[9]);contact_counts.add(n);observed[row['group']]=max(observed.get(row['group'],0),n)
    if reads!=r['transport_reads'] or hits!=r['transport_hits'] or max(contact_counts)!=3:raise AssertionError('Incomplete full3-contact/cache coverage')
    report=dict(passed=True,reference_sha256=digest(folder/'reference.json'),auditor_sha256=digest(__file__),cases=3640,pairs=46,groups=r['groups'],
        all_raw_vertices_preserved=True,original_indices_and_graphs_exact=True,packet_abi_replayed=True,
        contact_counts=sorted(contact_counts),group_maximum_contacts=observed,maximum_error=maximum,transport_reads=reads,transport_hits=hits,
        native_verified=False,connected_physics_verified=False,task_success=False,scope='Independent complete raw packet/CPU replay versus original public C collision dispatch; hardware and solver integration pending',checked_at=now())
    write_json(folder/'audit.json',report);print('PLANE_MESH_AUDIT',report,flush=True);return report


if __name__=='__main__':audit()
