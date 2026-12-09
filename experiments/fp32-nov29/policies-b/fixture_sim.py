from record import EpisodeRecorder
import pathlib,sys
from multiprocessing.connection import Client
import numpy as np
from libero.libero import benchmark,get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from libero_client import CameraGate,quat2axisangle,LIBERO_DUMMY_ACTION,MAX_STEPS
suite_name='libero_spatial'
suite=benchmark.get_benchmark_dict()[suite_name]()
task=suite.get_task(0)
bddl=pathlib.Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file
env=OffScreenRenderEnv(bddl_file_name=str(bddl),camera_heights=256,camera_widths=256)
gate=CameraGate(True)
np.random.seed(7)
env.seed(7)
gate.on=True
env.reset()
gate.install(env)
obs=env.set_init_state(suite.get_task_init_states(0)[0])
for i in range(10):
    gate.on=(i==9)
    obs,_,_,_=env.step(LIBERO_DUMMY_ACTION)
state=np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat']),obs['robot0_gripper_qpos']].astype('float32')
front,hand=[np.ascontiguousarray(obs[k][::-1,::-1]) for k in ('agentview_image','robot0_eye_in_hand_image')]
np.savez_compressed(sys.argv[1],front=front,hand=hand,state=state,task=np.array(task.language))
env.close()
