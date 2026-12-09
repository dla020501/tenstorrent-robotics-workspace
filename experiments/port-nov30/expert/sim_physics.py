from record import EpisodeRecorder
import os,pathlib,sys,json
from multiprocessing.connection import Client
import numpy as np
from libero.libero import benchmark,get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from libero_client import CameraGate,quat2axisangle,LIBERO_DUMMY_ACTION,MAX_STEPS
conn=Client(sys.argv[1])
suite_name=sys.argv[2]
suite=benchmark.get_benchmark_dict()[suite_name]()
task=suite.get_task(0)
bddl=pathlib.Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file
env=OffScreenRenderEnv(bddl_file_name=str(bddl),camera_heights=256,camera_widths=256)
gate=CameraGate(True)
while True:
    cmd=conn.recv()
    if cmd=='stop': break
    np.random.seed(7)
    env.seed(7)
    gate.on=True
    env.reset()
    gate.install(env)
    obs=env.set_init_state(suite.get_task_init_states(0)[int(cmd[1]) if isinstance(cmd,tuple) else 0])
    for i in range(10):
        gate.on=(i==9)
        obs,_,_,_=env.step(LIBERO_DUMMY_ACTION)
    recorder=EpisodeRecorder()
    recorder.frame(env)
    done=False
    steps=0
    obj=env.env.object_states_dict['alphabet_soup_1']
    target=env.env.object_states_dict['basket_1_contain_region']
    def snapshot(s,a):
        pos=obj.get_geom_state()['pos'].copy()
        goal=target.get_geom_state()['pos'].copy()
        return dict(step=s,object_m=pos.tolist(),basket_region_m=goal.tolist(),gripper_m=obs['robot0_eef_pos'].tolist(),object_basket_xy_m=float(np.linalg.norm((pos-goal)[:2])),contact=bool(target.check_contact(obj)),contained=bool(target.check_contain(obj)),arm=a)
    trace=[snapshot(0,None)]
    while not done and steps<MAX_STEPS[suite_name]:
        state=np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat']),obs['robot0_gripper_qpos']].astype('float32')
        ims=[np.ascontiguousarray(obs[k][::-1,::-1]) for k in ('agentview_image','robot0_eye_in_hand_image')]
        assert all(x.max()>0 for x in ims)
        conn.send(('obs',task.language,*ims,state))
        acts=conn.recv()
        for i,act in enumerate(acts):
            gate.on=(i==len(acts)-1)
            obs,_,done,_=env.step(act)
            steps+=1
            trace.append(snapshot(steps,act))
            if steps%2==0 or done:
                recorder.frame(env)
            if steps%30==0: print("environment_step",steps,flush=True)
            if done or steps>=MAX_STEPS[suite_name]: break
    recorder.finish(bool(done),steps)
    dest=pathlib.Path(__file__).parent/'results'/('physics-'+recorder.path.stem+'.json')
    dest.write_text(json.dumps(trace))
    conn.send(('done',bool(done),steps))
env.close()
