"""Native-friendly connected-component iteration requests for the full scene.

Computes minimum requested counts for each dynamic contact component. Actual
PhysX batching may over-iterate components; this does not claim its scheduling.
"""
import numpy as np
import jax.numpy as jp


def function(model):
    roots=np.unique(model.body_rootid[model.jnt_bodyid]).astype(np.int32)
    if len(roots)!=3 or (model.nv,model.nq)!=(54,57):raise ValueError('Require the complete original two-robot/payload scene')
    pairs=np.array([(0,1),(0,2),(1,2)],np.int32)
    basis=np.zeros((3,3,3),np.float32)
    for i,(a,b) in enumerate(pairs):basis[i,a,b]=basis[i,b,a]=1
    dofs=np.zeros((3,model.nv),np.float32);positions=np.zeros((3,model.nq),np.float32)
    for i,joint in enumerate(model.jnt_bodyid):
        actor=int(np.flatnonzero(roots==model.body_rootid[joint])[0])
        start=int(model.jnt_dofadr[i]);stop=int(model.jnt_dofadr[i+1]) if i+1<model.njnt else model.nv
        qstart=int(model.jnt_qposadr[i]);qstop=int(model.jnt_qposadr[i+1]) if i+1<model.njnt else model.nq
        dofs[actor,start:stop]=1;positions[actor,qstart:qstop]=1
    def plan(edges,requests,total_dt):
        reach=jp.eye(3,dtype=jp.float32)+jp.sum(jp.asarray(basis)*edges[:,None,None],axis=0)
        for _ in range(2):reach=((reach@reach)>0).astype(jp.float32)
        counts=jp.max(jp.where(reach[:,:,None]>0,requests[None,:,:],0.),axis=1)
        label=jp.min(jp.where(reach>0,jp.arange(3,dtype=jp.float32)[None,:],3.),axis=1)
        return dict(reach=reach,counts=counts,sub_dt=total_dt/counts[:,0],bias=2./jp.sqrt(counts[:,0]),
            component=label,leader=(label==jp.arange(3,dtype=jp.float32)).astype(jp.uint32),
            dof_mask=reach@jp.asarray(dofs),qpos_mask=reach@jp.asarray(positions))
    return plan,roots,pairs
