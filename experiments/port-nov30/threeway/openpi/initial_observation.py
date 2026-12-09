from pathlib import Path
import hashlib,json,os
import numpy as np
from libero.libero import benchmark,get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import sys
root=Path(__file__).parent;sys.path.insert(0,str(root.parent/'heads'))
from libero_client import quat2axisangle,LIBERO_DUMMY_ACTION
suite=benchmark.get_benchmark_dict()['libero_object']();task=suite.get_task(0)
env=OffScreenRenderEnv(bddl_file_name=str(Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file),camera_heights=256,camera_widths=256)
np.random.seed(7);env.seed(7);env.reset();ob=env.set_init_state(suite.get_task_init_states(0)[0])
for step in range(10):ob,*_=env.step(LIBERO_DUMMY_ACTION)
im,wr=[np.ascontiguousarray(ob[k][::-1,::-1]) for k in ('agentview_image','robot0_eye_in_hand_image')]
st=np.r_[ob['robot0_eef_pos'],quat2axisangle(ob['robot0_eef_quat']),ob['robot0_gripper_qpos']].astype(np.float32)
sha=hashlib.sha256(im.tobytes()+wr.tobytes()+st.tobytes()).hexdigest()
assert sha==json.loads((root/'episode-cpu.json').read_text())['initial_observation_sha256']
np.savez(root/'rollout-first-observation.npz',im=im,wr=wr,st=st,task=np.array(task.language))
env.close()
