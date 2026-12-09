"""Independent contact/solver replay at an actual recorded original-task state.

CPU reference construction only: no recorded pose is a task success, and no
reference computation participates in a live NPU trajectory.
"""
import argparse
import fcntl
import hashlib
import os
import re
import sys
import numpy as np
from .storage import DATA,write_json,read_json,now,device_lock_path


def reference(run_id,control,box_depth_probe=False):
    # Here control is an actual native PHYSICS step, not a policy boundary.
    os.environ['JAX_PLATFORMS']='cpu'
    import jax
    import jax.numpy as jp
    import mujoco
    from mujoco import mjx
    from mujoco.mjx._src import constraint,collision_driver as driver
    from .decplm_broadphase import metadata
    from .decplm_compact import subset_state
    from .mujoco_task_run import checked_contract
    from .jax_newton import iteration
    from .decplm_parameter_world import digest
    checked_contract(run_id)
    root=DATA/'decplm';source=root/'rollouts'/run_id
    physical=source/'physics'/f'step-{control:05d}.npz';recorded=np.load(physical)
    m=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'));d=mujoco.MjData(m)
    d.qpos[:]=recorded['before_qpos'];d.qvel[:]=recorded['before_qvel'];d.ctrl[:]=recorded['after_ctrl']
    mujoco.mj_forward(m,d)
    model=mjx.put_model(m);state=mjx.put_data(m,d)
    state=state.replace(geom_xpos=jp.asarray(recorded['after_geom_xpos']),geom_xmat=jp.asarray(recorded['after_geom_xmat']))
    template,groups,_=metadata(model,state)
    materials=('includemargin','friction','solref','solreffriction','solimp')
    fields={name:np.asarray(getattr(template,name)).copy() for name in ('dist','pos','frame',*materials)}
    mapping={};used={}
    for group in groups:
        for start in range(group['contact_start'],group['contact_stop'],group['slots_per_pair']):
            pair=tuple(np.asarray(template.geom[start]).tolist());mapping[pair]=(start,group['slots_per_pair'])
    for contact in d.contact:
        pair=tuple(contact.geom.tolist())
        if pair not in mapping:raise ValueError('C contact pair orientation differs from fixed schema: '+str(pair))
        start,slots=mapping[pair];offset=used.get(pair,0)
        if offset>=slots:raise ValueError('C contact count exceeds original slot contract')
        for name in fields:
            target=fields[name][start+offset]
            fields[name][start+offset]=np.asarray(getattr(contact,name)).reshape(np.shape(target))
        used[pair]=offset+1
    contact=template.replace(**{name:jp.asarray(value) for name,value in fields.items()})
    base=state.replace(contact=contact)
    contract=read_json(root/'compact/contract.json');selected=[g for g in groups if g['id'] in contract['groups']]
    suffix='-box-depth-probe' if box_depth_probe else ''
    directory=source/'contact-diagnostic'/f'step-{control:05d}';directory.mkdir(parents=True,exist_ok=False)
    report={'passed':False,'task_success':False,'control':control,'source_run':run_id,
            'compact_groups':contract['groups'],'constraint_rows':contract['constraint_rows'],
            'model_sha256':hashlib.sha256((root/'scene-mjx.mjb').read_bytes()).hexdigest(),
            'physical_sha256':digest(physical),'task_contract_sha256':digest(source/'task-contract.json'),
            'source_sha256':digest(__file__),
            'scope':'Read-only CPU contact/solver ablation at actual native pre-step pose, actual motor controls and native geometry; no physical trajectory mutation or acceptance',
            'c_contacts':int(d.ncon),'cases':[]}
    print('BASE',d.ncon,'C qacc max',float(abs(d.qacc).max()),flush=True)
    g14=next(g for g in groups if g['id']=='g14')
    key,pairs=list(driver._geom_groups(model).items())[14];geom=jp.asarray(np.asarray(pairs,dtype='int32')[:,:2])
    sat=driver._COLLISION_FUNC[key.types](model,base,key,geom)
    variants={'c_contacts':contact,'raw_sat':contact.replace(**{name:getattr(contact,name).at[g14['contact_start']:g14['contact_stop']].set(value)
                                                               for name,value in zip(('dist','pos','frame'),sat)})}
    # Diagnostic exact duplicate elimination; no production contact law changed.
    distances,positions,frames=[np.asarray(x).copy() for x in sat]
    removed=0
    for start in range(0,len(distances),4):
        for i in range(start,start+4):
            if distances[i]>=.001:continue
            if any(distances[j]==distances[i] and np.array_equal(positions[j],positions[i]) and np.array_equal(frames[j],frames[i])
                   for j in range(start,i)):
                distances[i]=1.;removed+=1
    variants['unique_sat']=variants['raw_sat'].replace(dist=variants['raw_sat'].dist.at[g14['contact_start']:g14['contact_stop']].set(jp.asarray(distances)))
    from .jax_manifold import unique_contacts
    production=unique_contacts(*sat,slots_per_pair=4)
    variants['production_unique_sat']=contact.replace(**{name:getattr(contact,name).at[g14['contact_start']:g14['contact_stop']].set(value)
        for name,value in zip(('dist','pos','frame'),production)})
    if box_depth_probe:
        # Isolate the C 3.3.2 box-box face path's half-depth convention. This
        # deliberately changes ONLY distance: it is an ablation, not a proposed
        # production contact law (edge paths and point placement differ too).
        probe=np.where(distances<0,distances*.5,distances)
        variants['half_depth_unique_sat']=variants['unique_sat'].replace(
            dist=variants['unique_sat'].dist.at[g14['contact_start']:g14['contact_stop']].set(jp.asarray(probe)))
        report['box_depth_probe']={'production_contact_law_changed':False,
             'scope':'CPU ablation: halve negative box-box distances only; preserve points/frames; not C/PhysX equivalence'}
    print('SAT duplicates removed',removed,flush=True)
    compact,_,_=subset_state(base,selected)
    make=jax.jit(lambda contact:constraint.make_constraint(model,compact.replace(contact=contact)),backend='cpu')
    compiled=jax.jit(lambda acc,mass,smooth,free,friction,jac,weight,target:iteration(model,compact.replace(
        qM=mass,qfrc_smooth=smooth,qacc_smooth=free,contact=compact.contact.replace(friction=friction),efc_J=jac,efc_D=weight,efc_aref=target),acc),backend='cpu')
    for name,full_contact in variants.items():
        selected_state,_,_=subset_state(base.replace(contact=full_contact),selected)
        solved=make(selected_state.contact)
        values=[solved.qacc_smooth,solved.qM,solved.qfrc_smooth,solved.qacc_smooth,solved.contact.friction,
                solved.efc_J,solved.efc_D,solved.efc_aref]
        np.savez(directory/f'{name}-inputs.npz',**{str(i):np.asarray(x) for i,x in enumerate(values)})
        for count in range(50):
            outputs=compiled(*values);values[0]=outputs[0]
            if int(outputs[3]):break
        error=float(abs(np.asarray(outputs[0])-d.qacc).max())
        np.savez(directory/f'{name}-reference.npz',**{str(i):np.asarray(x) for i,x in enumerate(outputs)},c_qacc=d.qacc)
        item={'name':name,'iterations':count+1,'converged':bool(outputs[3]),'max_c_qacc_error':error,'max_native_qacc_error':float(abs(np.asarray(outputs[0])-recorded['after_qacc']).max()),
              'payload_qacc':np.asarray(outputs[0])[:6].tolist(),'c_payload_qacc':d.qacc[:6].tolist(),
              'contact_force_max':float(abs(np.asarray(outputs[1])).max()),'duplicates_removed':removed if name in ('unique_sat','half_depth_unique_sat') else 0}
        report['cases'].append(item);print('CASE',item,flush=True)
    report.update(passed=all(case['converged'] for case in report['cases']),checked_at=now())
    write_json(directory/'reference.json',report)



if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--id',required=True);parser.add_argument('--step',type=int,required=True)
    args=parser.parse_args();reference(args.id,args.step,True)
