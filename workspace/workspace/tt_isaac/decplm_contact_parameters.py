"""Read-only audit of original contact authoring and the current NPU model.

The MJX contact law is not PhysX. Record concrete missing source features rather
than infer their equivalence from a successful port or a task result.
"""
import ast
import hashlib

import numpy as np

from .storage import DATA, ROOT, now, read_json, write_json


def run():
    import mujoco
    from .decplm_actuator_audit import TASK, numeric
    project=ROOT/'Decentralized-Pinch-Lift-Move'
    asset=project/'drail_extensions/drail_extensions/research_bikram/assets/go2_d1.py'
    task=project/TASK
    calls=[node for node in ast.walk(ast.parse(asset.read_text())) if isinstance(node,ast.Call)
           and ast.unparse(node.func).endswith('RigidBodyPropertiesCfg')]
    if len(calls)!=1:raise ValueError('Review changed source robot rigid-body configuration')
    values={keyword.arg:keyword.value for keyword in calls[0].keywords}
    maximum=numeric(values['max_depenetration_velocity'])
    tree=ast.parse(task.read_text())
    scene=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='SceneCfg')
    box=next(node.value for node in scene.body if isinstance(node,ast.Assign)
             and any(isinstance(target,ast.Name) and target.id=='box' for target in node.targets))
    offsets=[numeric(keyword.value) for node in ast.walk(box) if isinstance(node,ast.Call)
             and ast.unparse(node.func).endswith('CollisionPropertiesCfg')
             for keyword in node.keywords if keyword.arg=='contact_offset']
    if len(offsets)!=1:raise ValueError('Review changed source payload collision configuration')
    root=DATA/'decplm';model=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'))
    schema=read_json(root/'runtime/schema.json');names=schema['names']
    groups=read_json(root/'compact/contract.json')['groups']
    selected=np.concatenate([np.arange(g['contact_start'],g['contact_stop'])
                             for g in schema['groups'] if g['id'] in groups])
    with np.load(root/'runtime/initial.npz') as archive:
        solref=archive[str(names['contact.solref'])][selected].astype('float64')
        solimp=archive[str(names['contact.solimp'])][selected].astype('float64')
        pairs=archive[str(names['contact.geom'])][selected]
    robot_bodies=np.asarray([(mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,i) or '').startswith(('robot0/','robot1/'))
                             for i in range(model.nbody)])
    robot_contacts=robot_bodies[model.geom_bodyid[pairs]].any(axis=1)
    timeconstant=np.maximum(solref[:,0],2*model.opt.timestep)
    damping=2/(solimp[:,1]*timeconstant)
    damping=np.where(solref[:,1]<=0,-solref[:,1]/solimp[:,1],damping)
    nl=read_json(root/'compact/contract.json')['limit_rows']
    probe=root/'failure-probe/policy-8582c1620d3643aa';native=read_json(probe/'native.json',{})
    evidence=[]
    for step in native.get('steps',[]):
        with np.load(probe/step['file']) as archive:
            jac=archive['newton.input.5'][nl::3].astype('float64')
            target=archive['newton.input.7'][nl::3].astype('float64')
            velocity=archive['before.qvel'].astype('float64')
        if len(jac)!=len(damping):raise ValueError('Actual constraint layout changed; regenerate the parameter audit')
        # aref=-B*Jv-K*I*position: isolate the positional bias, not body speed.
        bias=target/damping+jac@velocity
        evidence.append({'physics_step':step['step'],
                         'max_native_robot_contact_bias_velocity_m_s':float(np.max(bias[robot_contacts])),
                         'robot_contact_rows_above_authored_limit':int(np.count_nonzero((bias>maximum+1e-5)&robot_contacts))})
    result={'checked_at':now(),'task_success':False,'contact_equivalence_verified':False,
            'scope':'Original authored properties and recorded native reference bias; no physical state or force modification',
            'sources':{str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in (asset,task,root/'scene-mjx.mjb')},
            'robot_max_depenetration_velocity_m_s':maximum,
            'native_depenetration_bias_limit_implemented':False,
            'payload_contact_offset_m':offsets[0],
            'compiled_payload_margin_m':float(model.geom_margin[model.geom('payload_box').id]),
            'contact_offset_mapping_implemented':False,
            'native_bias_evidence':evidence,
            'limitation':'MJX penalty contacts currently omit the authored PhysX depenetration cap and contact offset. Positional bias is not a body-speed cap; correcting it requires a coupled contact response. Pinned PhysX source was inspected, but original SDK/TGS equivalence remains unverified.'}
    write_json(root/'source-contact-parameters-audit.json',result)
    return result


if __name__=='__main__':
    import json
    print(json.dumps(run(),ensure_ascii=False))
