"""Conservative full-scene AABBs with per-shape speculative-contact offsets."""
import numpy as np
import jax.numpy as jp


def function(model,groups,full_pairs,contact_offset):
    pairs=np.concatenate([full_pairs[g['contact_start']:g['contact_stop']:g['slots_per_pair']] for g in groups])
    first,second=pairs.T
    select_a=jp.asarray(np.eye(model.ngeom,dtype=np.float32)[first]);select_b=jp.asarray(np.eye(model.ngeom,dtype=np.float32)[second])
    bounds=np.array(model.geom_aabb,np.float32);plane=np.asarray(model.geom_type)==0;bounds[plane]=0
    membership=np.zeros((len(groups),len(pairs)),np.float32);cursor=0
    for i,g in enumerate(groups):membership[i,cursor:cursor+g['pair_count']]=1;cursor+=g['pair_count']
    margin=jp.asarray(contact_offset[first]+contact_offset[second]+2e-4)
    def broadphase(position,rotation):
        center=position
        extent=jp.zeros_like(position)
        for axis in range(3):
            center=center+rotation[:,:,axis]*jp.asarray(bounds[:,axis:axis+1])
            extent=extent+jp.abs(rotation[:,:,axis])*jp.asarray(bounds[:,axis+3:axis+4])
        a=select_a@center;b=select_b@center;ea=select_a@extent;eb=select_b@extent
        gap=jp.abs(a-b)-ea-eb
        box=jp.all(gap<=margin[:,None],axis=1)
        normal=select_a@rotation[:,:,2]
        plane_gap=jp.sum((b-select_a@position)*normal,axis=1)-jp.sum(eb*jp.abs(normal),axis=1)
        possible=jp.where(jp.asarray(plane[first]),plane_gap<=margin,box)
        active=jp.asarray(membership)@possible.astype(jp.float32)>0
        return possible.astype(jp.uint32),active.astype(jp.uint32)
    return broadphase,pairs
