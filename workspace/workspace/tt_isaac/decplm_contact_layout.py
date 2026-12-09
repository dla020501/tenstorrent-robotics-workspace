"""Preserve recorded physical contact rows when adding previously inactive slots."""
import numpy as np


def slots(groups):
    values=np.concatenate([np.arange(g['contact_start'],g['contact_stop']) for g in groups])
    if len(values)!=len(np.unique(values)) or np.any(np.diff(values)<=0):
        raise ValueError('Contact groups must have unique original slots in model order')
    return values


def extend_recorded_system(friction,jac,weight,target,old_groups,new_groups,limit_rows,new_friction):
    old=slots(old_groups);new=slots(new_groups)
    positions=np.searchsorted(new,old)
    if np.any(positions>=len(new)) or not np.array_equal(new[positions],old):
        raise ValueError('Recorded physical contact slots cannot be removed or relabeled')
    expected=limit_rows+3*len(old)
    if (len(friction)!=len(old) or len(jac)!=expected or len(weight)!=expected or len(target)!=expected
        or len(new_friction)!=len(new)):
        raise ValueError('Recorded contact row layout does not match original slots')
    rows=np.r_[np.arange(limit_rows),limit_rows+(positions[:,None]*3+np.arange(3)).reshape(-1)]
    new_rows=limit_rows+3*len(new)
    extended_jac=np.zeros((new_rows,jac.shape[1]),dtype=jac.dtype)
    extended_weight=np.zeros(new_rows,dtype=weight.dtype);extended_target=np.zeros(new_rows,dtype=target.dtype)
    extended_friction=np.asarray(new_friction,dtype=friction.dtype).copy()
    extended_jac[rows]=jac;extended_weight[rows]=weight;extended_target[rows]=target
    extended_friction[positions]=friction
    return extended_friction,extended_jac,extended_weight,extended_target
