"""Reuse proven ground equations with the expanded C manifold address space.

The existing g0/g5 contact addresses precede the expanded g14 segment. Only
unused input tails are projected; all force/sensor output addresses are retained.
This candidate is isolated from the running original-policy episode.
"""
import hashlib
import json
import numpy as np


GROUPS=('g0','g5')


def layout(old_schema,new_schema,contract):
    old_count=old_schema['shapes'][str(old_schema['names']['contact.dist'])][0]
    new_count=new_schema['shapes'][str(new_schema['names']['contact.dist'])][0]
    old_rows=old_schema['shapes'][str(old_schema['names']['efc_force'])][0]
    new_rows=new_schema['shapes'][str(new_schema['names']['efc_force'])][0]
    if (old_count,new_count,old_rows,new_rows)!=(7757,12495,23307,37521):raise ValueError('Unexpected original/expanded observer layout')
    if contract['groups']!=list(GROUPS) or contract['constraint_rows']!=246 or contract['limit_rows']!=36:
        raise ValueError('Require all original ground/foot contacts and joint-limit rows')
    dynamic={old_schema['names'][n] for n in ('contact.dist','contact.pos','contact.frame')}
    if any(new_schema['names'][n]!=old_schema['names'][n] for n in old_schema['names']):raise ValueError('Data leaf identity changed')
    indices=[]
    for name in GROUPS:
        first=next(g for g in old_schema['groups'] if g['id']==name);second=next(g for g in new_schema['groups'] if g['id']==name)
        if first!=second:raise ValueError('Ground contact addresses/types/pairs changed')
        if first['contact_stop']>old_count:raise ValueError('Projected prefix loses a selected contact')
        indices.extend(range(first['contact_start'],first['contact_stop']))
    rows=np.r_[np.arange(36),36+(np.asarray(indices)[:,None]*3+np.arange(3)).ravel()].astype('int32')
    if len(rows)!=246 or rows.max()>=old_rows:raise ValueError('Original selected force addresses changed')
    return dict(groups=list(GROUPS),old_contact_slots=old_count,full_contact_slots=new_count,
        old_constraint_rows=old_rows,full_constraint_rows=new_rows,constraint_rows=246,limit_rows=36,
        input_leaves=contract['input_leaves'],dynamic_leaves=sorted(dynamic),indices=indices,rows=rows.tolist(),
        force_tail_rows=new_rows-old_rows,all_original_pairs_preserved=True,physics_cpu_fallback=False)


def project(values,info):
    """CPU reference for the device prefix projection; no physical computation."""
    result=[]
    for leaf,value in zip(info['input_leaves'],values,strict=True):
        if leaf in info['dynamic_leaves']:
            if value.shape[0]!=info['full_contact_slots']:raise ValueError('Require full expanded contact input')
            value=value[:info['old_contact_slots']]
        result.append(value)
    return result


def extend(force,info):
    """All nonselected old rows must already be zero, as in the proven graph."""
    if force.shape!=(info['old_constraint_rows'],):raise ValueError('Unexpected original force buffer')
    omitted=np.ones(len(force),dtype=bool);omitted[info['rows']]=False
    if np.any(force[omitted]):raise ValueError('Ground-only expansion contains an unselected force')
    return np.r_[force,np.zeros(info['force_tail_rows'],dtype=force.dtype)]


def select(active,force_full=False):
    return 'ground' if not force_full and set(active)<=set(GROUPS) else 'full'


def program(kind,graph,utils,info,world):
    """Wrap the original generated program before persistent slots/traces exist."""
    from .decplm_world import Program
    result=Program(graph,utils);original=result.module._main;tt=world.ttnn
    if kind=='constraints':
        def wrapped(values):
            projected=[]
            for leaf,value in zip(info['input_leaves'],values,strict=True):
                if leaf in info['dynamic_leaves']:
                    if value.shape[0]!=info['full_contact_slots']:raise ValueError('Require full contact arrays on NPU')
                    end=list(value.shape);end[0]=info['old_contact_slots']
                    value=tt.slice(value,[0]*len(end),end,[1]*len(end))
                projected.append(value)
            return original(projected)
        result.module._main=wrapped
    elif kind=='expand':
        # Persistent zero constant exists before any trace preparation/capture.
        zero=world.upload(np.zeros(info['force_tail_rows'],dtype='float32'))
        def wrapped(values):
            output=original(values)
            return [tt.concat([output[0],zero],dim=0)]
        result.module._main=wrapped
    elif kind!='newton':raise ValueError('Unknown ground bridge stage')
    from .decplm_parameter_world import digest
    result.graph_sha256=hashlib.sha256(json.dumps(dict(original=result.graph_sha256,adapter=digest(__file__),kind=kind,layout=info),sort_keys=True).encode()).hexdigest()
    return result
