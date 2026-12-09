"""Original C witnesses and metadata for five missing full-batch providers."""
import ctypes
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
GROUPS=('g32','g41','g42','g80','g92')


def directory():return DATA/'decplm/mujoco-adaptive/batch-extra-contacts-v1'


def prepare():
    import mujoco
    assert mujoco.__version__=='3.3.2'
    root=DATA/'decplm';base=root/'mujoco-adaptive';folder=directory();folder.mkdir(parents=True,exist_ok=True);path=folder/'reference.json'
    if path.exists():raise FileExistsError('Preserve additional provider reference')
    coverage=read_json(base/'batch-world-v1/coverage.json');assert coverage['passed'] and closed(coverage['sources_sha256']) and set(coverage['missing_groups'])==set(GROUPS)
    hashes={**coverage['sources_sha256'],str(base/'batch-world-v1/coverage.json'):digest(base/'batch-world-v1/coverage.json'),str(Path(__file__)):digest(__file__)}
    proof=read_json(base/'batch-collision-v1/audit.json');assert proof['passed'] and closed(proof['sources_sha256']);hashes.update(proof['sources_sha256'])
    schema=read_json(root/'runtime/schema.json');model=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'));model.geom_size[:]=model.geom_size.astype('float32').astype('float64');data=mujoco.MjData(model)
    with np.load(root/'runtime/initial.npz') as a:geom=a[str(schema['names']['contact.geom'])].copy()
    oracle=ctypes.CDLL(str(base/'cad-additional-v1/oracle.so')).cad_oracle;ptr=ctypes.POINTER(ctypes.c_double);oracle.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ptr];oracle.restype=ctypes.c_int
    records=[]
    for name in GROUPS:
        group=next(g for g in schema['groups'] if g['id']==name);slots=group['slots_per_pair'];pairs=geom[group['contact_start']:group['contact_stop']:slots];packed=[]
        for first,second in pairs:
            first,second=int(first),int(second);counts=[];graphs=[];starts=[]
            for g in (first,second):
                if model.geom_type[g]==2:counts.append(0);graphs.append(np.empty(0,dtype='int32'));starts.append(0);continue
                assert model.geom_type[g]==7
                mesh=int(model.geom_dataid[g]);starts.append(int(model.mesh_vertadr[mesh]));counts.append(int(model.mesh_vertnum[mesh]));begin=int(model.mesh_graphadr[mesh]);end=int(model.mesh_graphadr[mesh+1]) if mesh+1<model.nmesh else len(model.mesh_graph);assert begin>=0 and end>begin;graphs.append(model.mesh_graph[begin:end].astype('int32'))
            graph=np.concatenate(graphs);assert len(graph)+16<=8176
            desc=np.array([model.geom_type[first],model.geom_type[second],*counts,len(graphs[0]),len(graphs[1]),50,0],dtype='int32');packet=np.zeros(8192,dtype='uint32');packet[:2]=[first,second];packet[2:10]=desc.view('uint32');packet[10:12]=starts;packet[16:16+len(graph)]=graph.view('uint32');packet[8176:]=np.r_[model.geom_size[[first,second]].ravel(),0.,model.opt.ccd_tolerance].view('uint32');packed.append(packet)
        np.savez_compressed(folder/(name+'-metadata.npz'),packed=np.asarray(packed),pairs=pairs)
        first,second=map(int,pairs[0]);position=np.zeros((118,3),dtype='float32');rotation=np.broadcast_to(np.eye(3,dtype='float32'),(118,3,3)).copy();direction=np.array([1.,.31,.17]);direction/=np.linalg.norm(direction);found=False
        for fraction in (.75,.5,.25,0.,-.25):
            position[second]=direction*fraction*(model.geom_rbound[first]+model.geom_rbound[second]);data.geom_xpos[:]=position;data.geom_xmat[:]=rotation.reshape(-1,9);out=np.full((50,13),np.nan);count=oracle(model._address,data._address,first,second,out.ctypes.data_as(ptr))
            if count==1:found=True;break
        assert found,'Original C loaded witness required: '+name
        np.savez_compressed(folder/(name+'-loaded.npz'),position=position,rotation=rotation)
        records.append(dict(group=name,slots=slots,pairs=len(pairs),family='additional' if name=='g80' else 'convex',loaded_contact_count=1))
    paths=[*folder.glob('*.npz'),base/'cplanemesh-v1/geometry.npz',ROOT/'tt_isaac/mujoco_batch_cad_runtime.py',ROOT/'tt_isaac/kernels/mujoco_batch_additional_geometry_reader.cpp',ROOT/'tt_isaac/kernels/mujoco_batch_convex_geometry_reader.cpp'];hashes.update({str(p):digest(p) for p in paths})
    write_json(path,dict(passed=True,groups=records,sources_sha256=hashes,geometry=str(base/'batch-world-v1/coverage-geometry.npz'),real_inputs=256,loaded_inputs_per_group=1,checked_at=now()));print('EXTRA_CONTACT_REFERENCE_PASS',flush=True)

if __name__=='__main__':prepare()
