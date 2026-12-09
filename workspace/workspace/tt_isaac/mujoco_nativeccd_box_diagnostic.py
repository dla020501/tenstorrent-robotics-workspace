"""Offline g15 SAT/original-C comparison at the actual policy step776 failure."""
import ctypes
import os
from pathlib import Path
import numpy as np

from .storage import DATA,ROOT,read_json,write_json,now
from .decplm_parameter_world import digest


def run():
    os.environ['JAX_PLATFORMS']='cpu'
    import jax
    import mujoco
    from mujoco import mjx
    from mujoco.mjx._src import collision_driver as driver
    from .convex_geometry import rebuild_convex_geometry
    from .jax_manifold import unique_contacts
    from .mujoco_g29_task_run import checked_contract
    identifier='mujoco-policy-g29-215592abadef428e';checked_contract(identifier)
    file=DATA/'decplm/rollouts'/identifier/'physics/step-00776.npz'
    folder=DATA/'decplm/mujoco-adaptive/nativeccd-box-diagnostic-v1';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'diagnostic.json').exists():raise FileExistsError('Preserve actual box/mesh failure analysis')
    with np.load(file) as a:record={k:a[k].copy() for k in a.files}
    m=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));model,_=rebuild_convex_geometry(mjx.put_model(m));template=mjx.make_data(m)
    key,raw=list(driver._geom_groups(model).items())[15];pairs=np.asarray(raw,dtype='int32')[:,:2]
    if tuple(key.types)!=(6,7) or tuple(key.data_ids)!=(-1,16) or len(pairs)!=104:raise ValueError('Preserve original complete g15 geometry')
    def function(position,rotation):
        result=driver._COLLISION_FUNC[key.types](model,template.replace(geom_xpos=position,geom_xmat=rotation),key,pairs)
        return unique_contacts(*result,slots_per_pair=4)
    print('BOX_DIAGNOSTIC_SAT_BEGIN',flush=True)
    sat=[np.asarray(x) for x in jax.jit(function,backend='cpu')(record['after_geom_xpos'],record['after_geom_xmat'])]
    np.savez(folder/'sat.npz',dist=sat[0],pos=sat[1],frame=sat[2],pairs=pairs)
    from .mujoco_nativeccd_os_device import directory as detector_directory,checked_native
    checked_native();library=detector_directory()/'oracle.so';f=ctypes.CDLL(str(library)).oracle
    scalar=ctypes.POINTER(ctypes.c_double);f.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,scalar];f.restype=ctypes.c_int
    data=mujoco.MjData(m);data.geom_xpos[:]=record['after_geom_xpos'];data.geom_xmat[:]=record['after_geom_xmat'].reshape(-1,9)
    rows=[];all_c=[];original_sizes=m.geom_size.copy()
    for fp32 in (False,True):
        m.geom_size[:]=original_sizes.astype('float32').astype('float64') if fp32 else original_sizes
        for i,(first,second) in enumerate(pairs):
            out=np.full((50,13),np.nan);n=f(m._address,data._address,int(first),int(second),out.ctypes.data_as(scalar))
            s=slice(i*4,i*4+4);active=np.flatnonzero(sat[0][s]<0)
            if n or len(active):rows.append(dict(pair=[int(first),int(second)],fp32_parameters=fp32,c_count=n,
                c_contacts=out[:n].tolist(),sat_count=len(active),sat_dist=sat[0][s][active].tolist(),
                sat_pos=sat[1][s][active].tolist(),sat_frame=sat[2][s][active].reshape(len(active),9).tolist()))
            if fp32:all_c.append(out)
    np.savez(folder/'original-c.npz',contacts=np.array(all_c),pairs=pairs)
    report=dict(state='checked',passed=True,cases=rows,pairs=104,source_file=str(file),source_sha256=digest(file),
        sources_sha256={str(p):digest(p) for p in (Path(__file__),ROOT/'tt_isaac/convex_geometry.py',ROOT/'tt_isaac/jax_manifold.py',
            DATA/'decplm/scene-mjx.mjb',library,DATA/'decplm/contacts/g15/codegen/graph_0/main.py')},
        outputs_sha256={p.name:digest(p) for p in folder.glob('*.npz')},
        task_success=False,native_verified=False,scope='CPU SAT/C comparison on actual native geometry; actual NPU contact replay remains separate',checked_at=now())
    write_json(folder/'diagnostic.json',report)
    for row in rows:print('BOX_DIAGNOSTIC',row,flush=True)
    return report


if __name__=='__main__':run()
