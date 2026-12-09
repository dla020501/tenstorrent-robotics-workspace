"""Mutable mass/inertia/arm-gain and batched core dynamics for the real scene.

The existing nominal task worker is untouched. These gates exercise the complete
54-body model's articulated stages; contacts, randomized DCMotor gains, interval
wrenches and the original randomization manager still need runtime integration.
"""
import argparse
import ast
import copy
import hashlib
import os
from pathlib import Path
import re

import numpy as np

from .storage import DATA,ROOT,read_json,write_json,now

POLICY='decplm-parameterized-core-v1'
FIELDS=('body_mass','body_inertia','body_subtreemass','body_invweight0',
        'dof_invweight0','actuator_gainprm','actuator_biasprm')
STAGES=('kinematics','com_pos','crb','factor_m','transmission',
        'fwd_velocity','fwd_actuation','fwd_acceleration')
TASKS=ROOT/'Decentralized-Pinch-Lift-Move/drail_extensions/drail_extensions/research_bikram/tasks/go2_d1_box_saw'
BASE=TASKS/'go2_d1_marl_box_reach/go2_d1_marl_box_reach_env_cfg.py'
MOVING=TASKS/'go2_d1_marl_box_reach_touch_lift_and_move/go2_d1_marl_box_reach_touch_lift_and_move_env_cfg.py'
FINETUNE=TASKS/'go2_d1_marl_box_reach_touch_lift_and_move_finetuning/go2_d1_marl_box_reach_touch_lift_and_move_finetuning_env_cfg.py'


def source_hashes():
    paths=[BASE,MOVING,FINETUNE,Path(__file__),Path(__file__).with_name('mjx_parameter_partition.py')]
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def body_patterns():
    constants={node.targets[0].id:ast.literal_eval(node.value) for node in ast.parse(BASE.read_text()).body
               if isinstance(node,ast.Assign) and len(node.targets)==1
               and isinstance(node.targets[0],ast.Name) and node.targets[0].id in ('LEG_BODY_NAMES','ARM_BODY_NAMES')}
    if set(constants)!={'LEG_BODY_NAMES','ARM_BODY_NAMES'}:raise ValueError('Original body selection changed')
    return [re.compile(pattern) for values in constants.values() for pattern in values]


def case_models(base):
    import mujoco
    patterns=body_patterns()
    selected=[i for i in range(base.nbody) if any(pattern.fullmatch(
        (mujoco.mj_id2name(base,mujoco.mjtObj.mjOBJ_BODY,i) or '').split('/')[-1]) for pattern in patterns)]
    if not selected or any(base.body_mass[i]<=0 for i in selected):
        raise ValueError('Original randomized robot body selection has no valid mass')
    payload=mujoco.mj_name2id(base,mujoco.mjtObj.mjOBJ_BODY,'payload')
    arms=[i for i in range(base.nu) if '/arm_' in mujoco.mj_id2name(base,mujoco.mjtObj.mjOBJ_ACTUATOR,i)]
    if payload<0 or len(arms)!=12:raise ValueError('Expected original payload and twelve arm drives')
    result=[];rng=np.random.default_rng(42)
    for number in range(4):
        model=copy.copy(base)
        if number:
            factors=(np.full(len(selected),.75 if number==1 else 1.25) if number<3
                     else rng.uniform(.75,1.25,len(selected)))
            model.body_mass[selected]*=factors
            model.body_inertia[selected]*=factors[:,None]
            mass=.1 if number==1 else 2. if number==2 else float(rng.uniform(.1,2.))
            model.body_inertia[payload]*=mass/base.body_mass[payload];model.body_mass[payload]=mass
            kp=(np.full(len(arms),.75 if number==1 else 1.25) if number<3 else rng.uniform(.75,1.25,len(arms)))
            kd=(np.full(len(arms),1.25 if number==1 else .75) if number<3 else rng.uniform(.75,1.25,len(arms)))
            model.actuator_gainprm[arms,0]*=kp;model.actuator_biasprm[arms,1]*=kp
            model.actuator_biasprm[arms,2]*=kd
            # Independent CPU fixture construction only. Runtime derived-property
            # updates have not been ported and receive no execution credit here.
            mujoco.mj_setConst(model,mujoco.MjData(model))
        result.append(model)
    return result,{'robot_body_ids':selected,'arm_actuator_ids':arms,'payload_body_id':payload,
                   'robot_mass_scale_range':[.75,1.25],'payload_mass_kg_range':[.1,2.],
                   'gain_scale_range':[.75,1.25],'bitwise_original_rng_equivalence':False}


def reference():
    os.environ['JAX_PLATFORMS']='cpu'
    import jax
    import jax.numpy as jp
    import mujoco
    from mujoco import mjx
    from mujoco.mjx._src import smooth,forward
    from .mjx_parameter_partition import ParameterizedStage
    root=DATA/'decplm';directory=root/'parameterized-core';directory.mkdir(exist_ok=True)
    model_path=root/'scene-mjx.mjb';base=mujoco.MjModel.from_binary_path(str(model_path))
    if (base.nbody,base.ngeom,base.nq,base.nv,base.nu)!=(54,118,57,54,36):
        raise ValueError('Require the complete original two-robot scene')
    models,selection=case_models(base)
    sources=[root/f'rollouts/policy-c20d28a06f59491a/boundaries/control-{control}.npz' for control in (129,176,297,350)]
    # Distinct actual pinch/lift/move configurations ensure batching cannot pass
    # by broadcasting one scene's kinematics or state across every environment.
    inputs=[];rng=np.random.default_rng(17);joints=base.actuator_trnid[:,0]
    for source in sources:
        with np.load(source,allow_pickle=False) as saved:qpos=saved['physics.qpos'].copy()
        velocity=rng.uniform(-.03,.03,base.nv);ctrl=np.zeros(base.nu)
        for actuator in selection['arm_actuator_ids']:
            ctrl[actuator]=qpos[base.jnt_qposadr[joints[actuator]]]+float(rng.uniform(-.002,.002))
        inputs.append((qpos,velocity,ctrl))
    jax_models=[mjx.put_model(model) for model in models]
    parameters=[{field:getattr(model,field) for field in FIELDS} for model in jax_models]
    states=[mjx.make_data(model).replace(qpos=jp.asarray(qpos),qvel=jp.asarray(velocity,dtype=jp.float32),
        ctrl=jp.asarray(ctrl,dtype=jp.float32)) for model,(qpos,velocity,ctrl) in zip(models,inputs)]
    batched=list(states)
    for number,(values,state) in enumerate(zip(parameters,states)):
        np.savez(directory/f'parameters-{number}.npz',**{k:np.asarray(v) for k,v in values.items()})
        leaves,_=jax.tree_util.tree_flatten(state)
        np.savez(directory/f'initial-state-{number}.npz',**{str(i):np.asarray(v) for i,v in enumerate(leaves) if v.size})
    cpu=[]
    for model,(qpos,velocity,ctrl) in zip(models,inputs):
        data=mujoco.MjData(model);data.qpos[:]=qpos;data.qvel[:]=velocity;data.ctrl[:]=ctrl
        mujoco.mj_forward(model,data);mass=np.empty((model.nv,model.nv));mujoco.mj_fullM(model,mass,data.qM)
        cpu.append((data,mass))
        np.savez(directory/f'independent-{len(cpu)-1}.npz',mass=mass,smooth=data.qfrc_smooth,
                 bias=data.qfrc_bias,actuator=data.qfrc_actuator,qpos=qpos,qvel=velocity,ctrl=ctrl)
    report={'state':'checking','passed':False,'policy':POLICY,'task_success':False,
        'source_sha256':source_hashes(),'model_sha256':hashlib.sha256(model_path.read_bytes()).hexdigest(),
        'pose_sources':{str(source):hashlib.sha256(source.read_bytes()).hexdigest() for source in sources},
        'selection':selection,'parameter_fields':FIELDS,'stages':[],'cases':[],
        'original_domain_randomization_verified':False,'npu_parameter_execution_verified':False,
        'scope':'Complete original articulated core; mutable inertial/arm-gain inputs and four-scene batching checked on CPU. No contact integration, original randomized training, or native NPU execution credit'}
    path=directory/'reference.json';write_json(path,report)
    try:
        for name in STAGES:
            fn=getattr(smooth,name,None) or getattr(forward,name)
            stage=ParameterizedStage(name,jax_models[0],states[0],fn,FIELDS)
            expected=[];actual=[]
            for number,(model,values,state) in enumerate(zip(jax_models,parameters,states)):
                args=stage.arguments(values,state)
                np.savez(directory/f'{name}-inputs-{number}.npz',**{str(i):np.asarray(v) for i,v in enumerate(args)})
                current=stage.run_cpu(values,state)
                # Isolate parameterization using the identical live Data input.
                # Independent C checks below still verify the complete pipeline.
                normal=jax.jit(lambda d:fn(model,d),backend='cpu')(state)
                a,_=jax.tree_util.tree_flatten(current);b,_=jax.tree_util.tree_flatten(normal)
                for index in stage.outputs:
                    np.testing.assert_allclose(np.asarray(a[index]),np.asarray(b[index]),rtol=1e-4,atol=1e-4,err_msg=name)
                np.savez(directory/f'{name}-reference-{number}.npz',**{str(i):np.asarray(a[i]) for i in stage.outputs})
                expected.append(normal);actual.append(current)
            batch_result=stage.run_batch_cpu(parameters,batched)
            batch_errors=[];batch_acceleration_force_differences=[]
            for normal,batch in zip(actual,batch_result):
                a,_=jax.tree_util.tree_flatten(normal);b,_=jax.tree_util.tree_flatten(batch)
                errors=[]
                for index in stage.outputs:
                    if a[index] is normal.qacc_smooth:
                        # An ill-conditioned articulated mass matrix amplifies
                        # FP32 upstream rounding. Measure the acceleration
                        # difference in physical force units, then independently
                        # check both complete pipelines against C below.
                        force=np.asarray(normal.qM,dtype='float64')@(np.asarray(a[index])-np.asarray(b[index]))
                        relative=float(np.linalg.norm(force)/max(1.,np.linalg.norm(np.asarray(normal.qfrc_smooth))))
                        if relative>=1e-4:raise AssertionError(('Batched acceleration force difference',relative))
                        batch_acceleration_force_differences.append(relative)
                    else:
                        np.testing.assert_allclose(np.asarray(a[index]),np.asarray(b[index]),rtol=1e-4,atol=1e-4,err_msg=name+' batch')
                    errors.append(float(np.max(abs(np.asarray(a[index])-np.asarray(b[index])))))
                batch_errors.append(max(errors,default=0.))
            states=actual;batched=batch_result
            report['stages'].append({**stage.info,'batch_size':4,'batch_max_errors':batch_errors,
                'batch_acceleration_force_differences':batch_acceleration_force_differences,'passed':True})
            write_json(path,report);print('PARAMETERIZED_CORE_CPU',name,stage.info['inputs'],batch_errors,flush=True)
        masses=[]
        for number,((data,mass),serial,batch) in enumerate(zip(cpu,states,batched)):
            for mode,state in [('serial',serial),('batch4',batch)]:
                actual={name:np.asarray(getattr(state,name)) for name in ('qM','qfrc_smooth','qfrc_bias','qfrc_actuator','qacc_smooth')}
                for name,expected in [('qM',mass),('qfrc_smooth',data.qfrc_smooth),
                                      ('qfrc_bias',data.qfrc_bias),('qfrc_actuator',data.qfrc_actuator)]:
                    np.testing.assert_allclose(actual[name],expected,rtol=1e-4,atol=1e-4,err_msg=f'case{number} '+name)
                residual=mass@actual['qacc_smooth']-data.qfrc_smooth
                balance=float(np.linalg.norm(residual)/max(1.,np.linalg.norm(data.qfrc_smooth)))
                if balance>=1e-4:raise AssertionError(('Independent C smooth-force balance',number,mode,balance))
                if mode=='serial':masses.append(actual['qM'])
                item={'case':number,'mode':mode,'payload_mass_kg':float(models[number].body_mass[selection['payload_body_id']]),
                      'mass_matrix_max_error':float(abs(actual['qM']-mass).max()),
                      'smooth_force_balance_relative_residual':balance,'passed':True}
                report['cases'].append(item);print('INDEPENDENT_C_PARAMETER_CORE',item,flush=True)
        report['mass_and_configuration_effect_norms']=[float(np.linalg.norm(m-masses[0])) for m in masses]
        if not all(x>1e-3 for x in report['mass_and_configuration_effect_norms'][1:]):
            raise AssertionError('Changed actual masses did not affect the complete articulated mass matrix')
        report['fixtures_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in sorted(directory.glob('*.npz'))}
        report.update(state='checked',passed=True,batch_size=4,complete_model={'bodies':54,'geoms':118,'qpos':57,'qvel':54,'actuators':36})
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['reference']);parser.parse_args()
    result=reference();raise SystemExit(0 if result['passed'] else 1)
