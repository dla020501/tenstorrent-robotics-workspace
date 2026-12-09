"""Read effective original task overrides without importing Isaac Lab."""
import ast
import hashlib
import math
import numpy as np
from .storage import DATA, ROOT, now, write_json

TASK = ('drail_extensions/drail_extensions/research_bikram/tasks/go2_d1_box_saw/'
        'go2_d1_marl_box_reach_touch_lift_and_move_finetuning/'
        'go2_d1_marl_box_reach_touch_lift_and_move_finetuning_env_cfg.py')


def numeric(node):
    if isinstance(node,ast.Constant) and type(node.value) in (int,float):return float(node.value)
    if isinstance(node,ast.BinOp) and isinstance(node.op,ast.Mult):return numeric(node.left)*numeric(node.right)
    if isinstance(node,ast.Call) and ast.unparse(node.func)=='math.radians' and len(node.args)==1 and not node.keywords:
        return math.radians(numeric(node.args[0]))
    raise ValueError('Unsupported source actuator expression: '+ast.unparse(node))


def effective_arm_values(source):
    tree=ast.parse(source); scenes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='SceneCfg']
    if len(scenes)!=1:raise ValueError('Expected original SceneCfg')
    methods=[n for n in scenes[0].body if isinstance(n,ast.FunctionDef) and n.name=='__post_init__']
    if len(methods)!=1:raise ValueError('Expected original SceneCfg.__post_init__')
    loops=[n for n in methods[0].body if isinstance(n,ast.For) and ast.unparse(n.target)=='robot'
           and ast.unparse(n.iter)=='[self.robot, self.robot_1]']
    if len(loops)!=1:raise ValueError('Expected two-robot actuator override loop')
    values={}
    for node in ast.walk(loops[0]):
        if not isinstance(node,ast.Assign):continue
        for target in node.targets:
            if not isinstance(target,ast.Attribute) or ast.unparse(target.value)!="robot.actuators['arm_joints']":continue
            if target.attr in values:raise ValueError('Repeated actuator assignment needs source review')
            values[target.attr]=numeric(node.value)
    expected={'stiffness','damping','velocity_limit','velocity_limit_sim','effort_limit','effort_limit_sim'}
    if set(values)!=expected:raise ValueError('Source actuator override contract changed')
    return values


def run(source_run=None):
    import mujoco
    path=ROOT/'Decentralized-Pinch-Lift-Move'/TASK
    source=path.read_text(); expected=effective_arm_values(source)
    root=DATA/'decplm'; model_path=root/'scene-mjx.mjb'
    model=mujoco.MjModel.from_binary_path(str(model_path)); actuators=[]
    for i in range(model.nu):
        name=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_ACTUATOR,i)
        if '/arm_' not in name:continue
        matches=(np.array_equal(model.actuator_forcerange[i],[-expected['effort_limit_sim'],expected['effort_limit_sim']])
                 and model.actuator_gainprm[i,0]==expected['stiffness']
                 and model.actuator_biasprm[i,1]==-expected['stiffness']
                 and model.actuator_biasprm[i,2]==-expected['damping'])
        actuators.append({'name':name,'effort_range_nm':model.actuator_forcerange[i].tolist(),
                          'stiffness':float(model.actuator_gainprm[i,0]),
                          'damping':float(-model.actuator_biasprm[i,2]),'matches_effective_task':bool(matches)})
    if len(actuators)!=12:raise ValueError('Expected six arm actuators on each of two robots')
    report={'checked_at':now(),'source_path':str(path.relative_to(ROOT)),
            'source_sha256':hashlib.sha256(source.encode()).hexdigest(),
            'model_sha256':hashlib.sha256(model_path.read_bytes()).hexdigest(),
            'effective_task_arm':expected,'actuators':actuators,
            'effort_and_pd_match':all(a['matches_effective_task'] for a in actuators),
            'velocity_limit_enforced':False,'task_success':False,
            'scope':'Original finetuning scene overrides vs compiled binary; no speed constraint or PhysX drive equivalence'}
    if source_run:
        import re
        from .decplm_checkpoint import load
        if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',source_run):raise ValueError('Invalid run ID')
        directory=root/'rollouts'/source_run
        load(directory/'checkpoint.npz',root,allow_physics_change=True)
        archive=np.load(directory/'states.npz',allow_pickle=False)
        ids=[int(model.jnt_dofadr[model.actuator_trnid[i,0]]) for i in range(model.nu)
             if '/arm_' in mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_ACTUATOR,i)]
        speeds=np.abs(archive['qvel'][:,ids]);limit=expected['velocity_limit_sim']
        row,column=np.unravel_index(np.argmax(speeds),speeds.shape)
        report['recorded_arm_speed']={'source_run':source_run,
              'states_sha256':hashlib.sha256((directory/'states.npz').read_bytes()).hexdigest(),
              'sampled_controls':len(speeds),'maximum_rad_s':float(speeds[row,column]),
              'maximum_at_control':int(archive['controls'][row]),
              'effective_source_limit_rad_s':limit,
              'joint_samples_above_limit':int(np.sum(speeds>limit)),
              'scope':'Recorded native qvel at completed controls only; no within-substep enforcement proof'}
    write_json(root/'effective-actuator-audit.json',report)
    print('ACTUATOR_AUDIT',report['effort_and_pd_match'],expected,flush=True)
    return report


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--run');run(parser.parse_args().run)
