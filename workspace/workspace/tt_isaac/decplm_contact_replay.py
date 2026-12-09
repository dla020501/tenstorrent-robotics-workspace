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
    os.environ['JAX_PLATFORMS']='cpu'
    import jax
    import jax.numpy as jp
    import mujoco
    from mujoco import mjx
    from mujoco.mjx._src import constraint,collision_driver as driver
    from .decplm_broadphase import metadata
    from .decplm_compact import subset_state
    from .decplm_checkpoint import load
    from .jax_newton import iteration
    root=DATA/'decplm';source=root/'rollouts'/run_id
    load(source/'checkpoint.npz',root,allow_physics_change=True)
    recorded=np.load(source/'states.npz');indices=np.flatnonzero(recorded['controls']==control)
    if len(indices)!=1:raise ValueError('Requested control is not recorded')
    m=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'));d=mujoco.MjData(m)
    d.qpos[:]=recorded['qpos'][indices[0]];d.qvel[:]=recorded['qvel'][indices[0]]
    # A common zero applied motor torque isolates contact response at this pose.
    mujoco.mj_forward(m,d)
    model=mjx.put_model(m);state=mjx.put_data(m,d)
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
    directory=root/'contact-replay'/f'{run_id}-{control}{suffix}';directory.mkdir(parents=True,exist_ok=True)
    report={'passed':False,'task_success':False,'control':control,'source_run':run_id,
            'compact_groups':contract['groups'],'constraint_rows':contract['constraint_rows'],
            'model_sha256':hashlib.sha256((root/'scene-mjx.mjb').read_bytes()).hexdigest(),
            'states_sha256':hashlib.sha256((source/'states.npz').read_bytes()).hexdigest(),
            'scope':'Independent CPU contact-law and solver diagnostic at recorded NPU pose; zero applied motor torque; no trajectory acceptance',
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
        item={'name':name,'iterations':count+1,'converged':bool(outputs[3]),'max_c_qacc_error':error,
              'payload_qacc':np.asarray(outputs[0])[:6].tolist(),'c_payload_qacc':d.qacc[:6].tolist(),
              'contact_force_max':float(abs(np.asarray(outputs[1])).max()),'duplicates_removed':removed if name in ('unique_sat','half_depth_unique_sat') else 0}
        report['cases'].append(item);print('CASE',item,flush=True)
    report.update(passed=all(case['converged'] for case in report['cases']),checked_at=now())
    write_json(directory/'reference.json',report)


def run_native(run_id,control):
    os.environ['TT_VISIBLE_DEVICES']='0'
    import torch,ttnn
    from .decplm_world import Program
    from .generated_runtime import device_only,RUNTIME_AUDIT_VERSION
    torch.set_num_threads(1)
    root=DATA/'decplm';directory=root/'contact-replay'/f'{run_id}-{control}'
    reference_report=read_json(directory/'reference.json')
    if reference_report['model_sha256']!=hashlib.sha256((root/'scene-mjx.mjb').read_bytes()).hexdigest():
        raise ValueError('Contact replay model changed')
    contract=read_json(root/'compact/contract.json')
    inputs=np.load(directory/(reference_report['cases'][0]['name']+'-inputs.npz'))
    if inputs['5'].shape[0]!=contract['constraint_rows']:
        raise ValueError('Compact solver layout changed; regenerate the CPU contact replay reference')
    validation=read_json(root/'component-compact-metal.json',{})
    if not validation.get('passed') or validation.get('groups')!=contract['groups']:
        raise ValueError('Current compact solver layout needs native validation')
    graph=root/'compact/newton/codegen/graph_0';sys.path.insert(0,str(graph));import utils
    report={'state':'running','numerical_comparison_passed':False,'task_success':False,
            'scope':'Native solver diagnostic on independently constructed contact systems; no trajectory acceptance',
            'runtime_audit_version':RUNTIME_AUDIT_VERSION,'cases':[]};device=None
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            program=Program(graph,utils);report['graph_sha256']=program.graph_sha256
            def upload(value):return ttnn.from_torch(torch.from_numpy(value.copy()),dtype=ttnn.float32,
                                                   layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            for case in reference_report['cases']:
                name=case['name'];inputs=np.load(directory/f'{name}-inputs.npz');values=[upload(inputs[str(i)]) for i in range(8)]
                with device_only(utils,allow_control_scalars=True):
                    for count in range(50):
                        outputs=program(values);values[0]=outputs[0]
                        converged=bool(utils.get_scalar_from_tensor(outputs[3]))
                        if converged:break
                actual={str(i):ttnn.to_torch(value).numpy() for i,value in enumerate(outputs)}
                expected=np.load(directory/f'{name}-reference.npz')
                errors=[float(abs(actual[str(i)]-expected[str(i)]).max()) for i in range(3)]
                matches=all(np.allclose(actual[str(i)],expected[str(i)],rtol=1e-4,atol=1e-2) for i in range(3))
                mass=inputs['1'].astype('float64');smooth=inputs['2'].astype('float64')
                inertial=mass@actual['0'];residual=inertial-smooth-actual['2']
                residual_scale=max(1.,np.linalg.norm(inertial),np.linalg.norm(smooth),np.linalg.norm(actual['2']))
                item={'name':name,'npu_iterations':count+1,'cpu_iterations':case['iterations'],
                      'npu_converged':converged,'cpu_converged':case['converged'],'max_errors_qacc_force_qfrc':errors,
                      'arrays_match':matches,'payload_qacc':actual['0'][:6].tolist(),
                      'force_balance_relative_residual':float(np.linalg.norm(residual)/residual_scale)}
                report['cases'].append(item);np.savez(directory/f'{name}-native.npz',**actual);print('NATIVE',item,flush=True)
            report.update(state='checked',numerical_comparison_passed=all(case['arrays_match'] for case in report['cases']))
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            write_json(directory/'native.json',{**report,'checked_at':now()})
            if device is not None:ttnn.close_mesh_device(device)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',default='policy-d1a8218a13c84448');parser.add_argument('--control',type=int,default=116)
    parser.add_argument('--native',action='store_true')
    parser.add_argument('--box-depth-probe',action='store_true',help='CPU-only contact-depth ablation; never used by a task rollout')
    args=parser.parse_args()
    if args.native and args.box_depth_probe:parser.error('The box-depth ablation constructs CPU diagnostics only')
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',args.run) or not 1<=args.control<=1500:parser.error('Invalid replay source')
    if args.native:run_native(args.run,args.control)
    else:reference(args.run,args.control,args.box_depth_probe)
