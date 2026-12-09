"""Reconstruct all additional CAD packets and replay original C dispatch."""
import ctypes
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_cad_additional_reference import directory


def audit():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned original C required')
    folder=directory();r=read_json(folder/'reference.json',{})
    if (folder/'audit.json').exists():raise FileExistsError('Preserve additional CAD audit')
    if not r.get('passed') or len(r.get('cases',[]))!=18780 or len(r.get('tables',[]))!=379 or len(r.get('groups',[]))!=12 or r.get('warning_cases')!=0:raise ValueError('Complete additional CAD reference required')
    for key in ('sources_sha256','recorded_sources_sha256','oracle_sources_sha256'):
        if not closed(r.get(key)):raise ValueError('Additional CAD source closure failed')
    if not closed({str(folder/n):sha for n,sha in r.get('outputs_sha256',{}).items()}):raise ValueError('Additional CAD output closure failed')
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));data=mujoco.MjData(model)
    with np.load(folder/'geometry.npz') as a:packets=a['packed'].copy();vertices=a['vertices'].copy();pairs=a['pairs'].copy()
    with np.load(folder/'all-cases.npz') as a:values={k:a[k].copy() for k in a.files}
    np.testing.assert_array_equal(vertices[:,:3],model.mesh_vert);np.testing.assert_array_equal(vertices[:,3:],0.)
    if packets.shape!=(379,8192) or vertices.shape!=(len(model.mesh_vert),8):raise ValueError('Complete original raw CAD table required')
    schema=read_json(DATA/'decplm/runtime/schema.json');coverage=read_json(DATA/'decplm/mujoco-adaptive/cad-coverage-v1/reference.json');wanted=set(coverage['missing_solver_groups'])
    with np.load(DATA/'decplm/runtime/initial.npz') as a:geom=a[str(schema['names']['contact.geom'])].copy()
    selected=[g for g in schema['groups'] if g['id'] in wanted and g['types'][0]!=0]
    expected_pairs=np.concatenate([geom[g['contact_start']:g['contact_stop']:g['slots_per_pair']] for g in selected]);np.testing.assert_array_equal(pairs,expected_pairs)
    if set(r['groups'])!={g['id'] for g in selected}:raise ValueError('Missing required non-plane group')
    for packet,pair in zip(packets,pairs,strict=True):
        np.testing.assert_array_equal(packet[:2],pair);counts=[];lengths=[];starts=[];graph=[]
        for geom_id in pair:
            if model.geom_type[geom_id]==2:counts.append(0);lengths.append(0);starts.append(0);continue
            if model.geom_type[geom_id]!=7:raise ValueError('Unexpected original primitive type')
            mesh=int(model.geom_dataid[geom_id]);begin=int(model.mesh_graphadr[mesh]);end=int(model.mesh_graphadr[mesh+1]) if mesh+1<model.nmesh else len(model.mesh_graph)
            counts.append(int(model.mesh_vertnum[mesh]));lengths.append(end-begin);starts.append(int(model.mesh_vertadr[mesh]));graph.extend(model.mesh_graph[begin:end])
        np.testing.assert_array_equal(packet[2:10].view('int32'),np.r_[model.geom_type[pair],counts,lengths,50,0].astype('int32'))
        np.testing.assert_array_equal(packet[10:12],starts);np.testing.assert_array_equal(packet[12:16],0)
        np.testing.assert_array_equal(packet[16:16+len(graph)].view('int32'),graph);np.testing.assert_array_equal(packet[16+len(graph):8176],0)
        np.testing.assert_array_equal(packet[8176:].view('float64'),np.r_[model.geom_size[pair].astype('float32').astype('float64').ravel(),0.,model.opt.ccd_tolerance])
    shapes={'inputs':(18780,32),'pair_indices':(18780,),'expected':(18780,13),'actual':(18780,2,13),'counts':(18780,2),'stats':(18780,2,10)}
    if {k:v.shape for k,v in values.items()}!=shapes:raise ValueError('Incomplete additional CAD case arrays')
    scalar=ctypes.POINTER(ctypes.c_double);integer=ctypes.POINTER(ctypes.c_int);single=ctypes.POINTER(ctypes.c_float);unsigned=ctypes.POINTER(ctypes.c_uint)
    oracle=ctypes.CDLL(str(folder/'oracle.so')).cad_oracle;oracle.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,scalar];oracle.restype=ctypes.c_int
    lib=ctypes.CDLL(str(folder/'cached.so'));lib.nativeccd_workspace_bytes.restype=ctypes.c_uint;lib.nativeccd_cache_clear.argtypes=[ctypes.c_void_p]
    function=lib.cad_cached_contacts;function.argtypes=[scalar,integer,single,ctypes.c_uint,unsigned,integer,scalar,scalar,ctypes.c_void_p,ctypes.c_void_p];function.restype=ctypes.c_int
    cache=ctypes.create_string_buffer(4096);lib.nativeccd_cache_clear(cache);workspace=ctypes.create_string_buffer(lib.nativeccd_workspace_bytes())
    maximum=0.;reads=0;hits=0;coincident=0;touching=0
    for i,x in enumerate(values['inputs']):
        row=r['cases'][i];pair_id=int(values['pair_indices'][i])
        if not 0<=pair_id<379 or row.get('case')!=i or row.get('pair_index')!=pair_id or not row.get('passed'):raise ValueError('Case index/coverage failure')
        packet=packets[pair_id];pair=pairs[pair_id];desc=packet[2:10].view('int32');graph=packet[16:16+int(desc[4]+desc[5])].view('int32')
        for j,g in enumerate(pair):data.geom_xpos[g]=x[j*15:j*15+3];data.geom_xmat[g]=x[j*15+3:j*15+12];model.geom_size[g]=x[j*15+12:j*15+15]
        if not np.isfinite(x).all() or x[30]!=0 or x[31]!=1e-6:raise ValueError('Changed CCD margin/tolerance or nonfinite input')
        ref=np.full((50,13),np.nan);n=oracle(model._address,data._address,int(pair[0]),int(pair[1]),ref.ctypes.data_as(scalar))
        output=np.full(13,np.nan);stats=np.zeros(10)
        count=function(x.ctypes.data_as(scalar),desc.ctypes.data_as(integer),vertices.ctypes.data_as(single),len(vertices),packet[10:12].ctypes.data_as(unsigned),graph.ctypes.data_as(integer),output.ctypes.data_as(scalar),stats.ctypes.data_as(scalar),workspace,cache)
        if n not in (0,1) or count!=n or row['contacts']!=[n,n] or row['expected_contacts']!=n or np.any(values['counts'][i]!=n) or stats[7] or stats[3]:raise AssertionError('Additional CAD contact/address mismatch')
        if n:
            for value in (values['expected'][i],*values['actual'][i],output):np.testing.assert_allclose(value,ref[0],rtol=5e-10,atol=5e-10);maximum=max(maximum,float(abs(value-ref[0]).max()))
        if row['kind'].startswith('original-sphere-degenerate-') and row['kind'].endswith('-0.0'):
            np.testing.assert_array_equal(x[:3],x[15:18]);assert n==1;coincident+=1
        if row['kind'].startswith('original-sphere-degenerate-') and row['kind'].endswith('-1.0'):
            assert n==1;touching+=1
        reads+=int(stats[8]);hits+=int(stats[9])
    if coincident!=135 or touching!=135 or reads!=r['transport_reads'] or hits!=r['transport_hits']:raise AssertionError('Missing analytic sphere boundary/cache coverage')
    report=dict(passed=True,reference_sha256=digest(folder/'reference.json'),auditor_sha256=digest(__file__),cases=18780,pairs=379,groups=r['groups'],
        all_raw_vertices_preserved=True,original_indices_and_graphs_exact=True,packet_abi_replayed=True,coincident_sphere_cases=coincident,touching_sphere_cases=touching,
        maximum_error=maximum,transport_reads=reads,transport_hits=hits,native_verified=False,connected_physics_verified=False,task_success=False,
        scope='Independent complete additional CAD packet replay against public C collision dispatch; physical device/solver integration pending',checked_at=now())
    write_json(folder/'audit.json',report);print('ADDITIONAL_CAD_AUDIT',report,flush=True);return report


if __name__=='__main__':audit()
