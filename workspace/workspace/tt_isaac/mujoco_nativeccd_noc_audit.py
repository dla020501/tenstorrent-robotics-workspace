"""Rebuild raw metadata from pinned MuJoCo and replay the saved packet ABI."""
import ctypes
import numpy as np
from .storage import DATA,ROOT,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_nativeccd_noc_reference import directory,GROUPS
from .mujoco_g29_status import closed


def audit():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned original C required')
    folder=directory();r=read_json(folder/'reference.json',{})
    if (folder/'audit.json').exists():raise FileExistsError('Preserve packet audit')
    if not r.get('passed') or len(r.get('cases',[]))!=1633 or not all(c.get('passed') for c in r['cases']):raise ValueError('Complete producer proof required')
    for hashes in (r.get('sources_sha256'),r.get('recorded_sources_sha256'),r.get('oracle_sources_sha256')):
        if not closed(hashes):raise ValueError('Proof source closure failed')
    if not closed({str(folder/name):sha for name,sha in r['outputs_sha256'].items()}):raise ValueError('Proof output closure failed')
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));data=mujoco.MjData(model)
    with np.load(folder/'geometry.npz') as a:packets=a['packed'].copy();vertices=a['vertices'].copy();pairs=a['pairs'].copy()
    with np.load(folder/'all-cases.npz') as a:cases={k:a[k].copy() for k in a.files}
    if packets.shape!=(59,8192) or vertices.shape!=(len(model.mesh_vert),8) or pairs.shape!=(59,2):raise ValueError('Bad geometry packet shape')
    np.testing.assert_array_equal(vertices[:,:3],model.mesh_vert)
    np.testing.assert_array_equal(vertices[:,3:],0.)
    schema=read_json(DATA/'decplm/runtime/schema.json')
    with np.load(DATA/'decplm/runtime/initial.npz') as a:geom=a[str(schema['names']['contact.geom'])].copy()
    expected_pairs=[]
    for group in GROUPS:
        row=next(g for g in schema['groups'] if g['id']==group)
        expected_pairs.extend(geom[row['contact_start']:row['contact_stop']:row['slots_per_pair']])
    np.testing.assert_array_equal(pairs,expected_pairs)
    for packet,pair in zip(packets,pairs,strict=True):
        np.testing.assert_array_equal(packet[:2],pair);graph=[];counts=[];lengths=[];starts=[]
        for g in pair:
            if model.geom_type[g]!=7:counts.append(0);lengths.append(0);starts.append(0);continue
            mesh=int(model.geom_dataid[g]);begin=int(model.mesh_graphadr[mesh]);end=int(model.mesh_graphadr[mesh+1]) if mesh+1<model.nmesh else len(model.mesh_graph)
            graph.extend(model.mesh_graph[begin:end]);counts.append(int(model.mesh_vertnum[mesh]));lengths.append(end-begin);starts.append(int(model.mesh_vertadr[mesh]))
        descriptor=np.r_[model.geom_type[pair],counts,lengths,50,0].astype('int32')
        np.testing.assert_array_equal(packet[2:10].view('int32'),descriptor);np.testing.assert_array_equal(packet[10:12],starts)
        np.testing.assert_array_equal(packet[16:16+len(graph)].view('int32'),graph)
        np.testing.assert_array_equal(packet[12:16],0);np.testing.assert_array_equal(packet[16+len(graph):8176],0)
        constants=np.r_[model.geom_size[pair].astype('float32').astype('float64').ravel(),0.,model.opt.ccd_tolerance]
        np.testing.assert_array_equal(packet[8176:].view('float64'),constants)
    expected_shapes={'inputs':(1633,32),'pair_indices':(1633,),'expected':(1633,13),'actual':(1633,3,13),'counts':(1633,3),'stats':(1633,3,10)}
    if {k:v.shape for k,v in cases.items()}!=expected_shapes:raise ValueError('Incomplete saved case arrays')
    scalar=ctypes.POINTER(ctypes.c_double);integer=ctypes.POINTER(ctypes.c_int);single=ctypes.POINTER(ctypes.c_float);unsigned=ctypes.POINTER(ctypes.c_uint)
    original=ctypes.CDLL(str(folder/'oracle.so')).oracle
    original.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,scalar];original.restype=ctypes.c_int
    lib=ctypes.CDLL(str(folder/'cached.so'));lib.nativeccd_workspace_bytes.restype=ctypes.c_uint;lib.nativeccd_cache_bytes.restype=ctypes.c_uint
    lib.nativeccd_cache_clear.argtypes=[ctypes.c_void_p];cached=lib.nativeccd_cached_contacts
    cached.argtypes=[scalar,integer,single,ctypes.c_uint,unsigned,integer,scalar,scalar,ctypes.c_void_p,ctypes.c_void_p];cached.restype=ctypes.c_int
    workspace=ctypes.create_string_buffer(lib.nativeccd_workspace_bytes());cache=ctypes.create_string_buffer(lib.nativeccd_cache_bytes());lib.nativeccd_cache_clear(cache)
    max_error=0.;reads=0;hits=0;contacts=0
    for i,x in enumerate(cases['inputs']):
        pair_id=int(cases['pair_indices'][i])
        if not 0<=pair_id<59 or r['cases'][i]['case']!=i or r['cases'][i]['pair_index']!=pair_id:raise ValueError('Case index mismatch')
        packet=packets[pair_id];pair=pairs[pair_id];desc=packet[2:10].view('int32');graph=packet[16:16+int(desc[4]+desc[5])].view('int32')
        for j,g in enumerate(pair):
            data.geom_xpos[g]=x[j*15:j*15+3];data.geom_xmat[g]=x[j*15+3:j*15+12];model.geom_size[g]=x[j*15+12:j*15+15]
        if x[30]!=0 or x[31]!=1e-6 or not np.isfinite(x).all():raise ValueError('Changed CCD configuration/nonfinite input')
        ref=np.full((50,13),np.nan);n=original(model._address,data._address,int(pair[0]),int(pair[1]),ref.ctypes.data_as(scalar))
        output=np.full(13,np.nan);stats=np.zeros(10)
        count=cached(x.ctypes.data_as(scalar),desc.ctypes.data_as(integer),vertices.ctypes.data_as(single),len(vertices),packet[10:12].ctypes.data_as(unsigned),
            graph.ctypes.data_as(integer),output.ctypes.data_as(scalar),stats.ctypes.data_as(scalar),workspace,cache)
        if n!=count or n not in (0,1) or stats[7] or np.any(cases['counts'][i]!=n):raise AssertionError('Packet contact count/address failure')
        if r['cases'][i]['contacts']!=[n]*3 or r['cases'][i]['expected_contacts']!=n:raise AssertionError('Producer count row failure')
        if n:
            for value in (cases['expected'][i],*cases['actual'][i],output):
                np.testing.assert_allclose(value,ref[0],rtol=5e-10,atol=5e-10);max_error=max(max_error,float(abs(value-ref[0]).max()))
        contacts+=n;reads+=int(stats[8]);hits+=int(stats[9])
    if reads!=r['transport_reads'] or hits!=r['transport_hits']:raise AssertionError('Cache traversal replay differs')
    report=dict(passed=True,reference_sha256=digest(folder/'reference.json'),auditor_sha256=digest(__file__),
        cases=1633,pairs=59,all_raw_vertices_preserved=True,original_indices_and_graphs_exact=True,
        packet_abi_replayed=True,all_model_raw_vertices=len(vertices),cache_bytes=len(cache),contacts=contacts,
        maximum_error=max_error,transport_reads=reads,transport_hits=hits,
        native_verified=False,task_success=False,scope='Independent raw packet reconstruction and CPU replay versus original C; hardware NoC pending',checked_at=now())
    write_json(folder/'audit.json',report);print('CAD_TRANSPORT_AUDIT',report,flush=True);return report


if __name__=='__main__':audit()
