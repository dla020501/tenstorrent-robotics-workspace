"""RDT2 24x20 relative-UMI actions to two UR5e OSC controllers, 30Hz."""
import numpy as np
from scipy.spatial.transform import Rotation
from data.umi.pose_util import pose10d_to_mat,mat_to_pose10d


def calibration():
    # Exact defaults in deploy/umi/real_world/real_inference_util.py.
    tracker_policy=np.eye(4);tracker_policy[:3,3]=[0,.078,-.026705]
    tracker_tcp=np.eye(4);tracker_tcp[:3,3]=[0,.070261,.272602]
    return np.linalg.inv(tracker_tcp)@tracker_policy


def poses(env):
    values=[]
    for robot in env.robots:
        value=np.eye(4);value[:3,3]=env.sim.data.site_xpos[robot.eef_site_id]
        value[:3,:3]=env.sim.data.site_xmat[robot.eef_site_id].reshape(3,3)
        values.append(value)
    return values


def decode_chunk(anchors,actions):
    assert actions.shape==(24,20) and np.isfinite(actions).all()
    transform=calibration();targets=[]
    for arm in range(2):
        relative=pose10d_to_mat(actions[:,arm*10:arm*10+9])
        targets.append(anchors[arm]@transform@relative@np.linalg.inv(transform))
    return targets


def encode_targets(anchors,targets,widths):
    transform=calibration();actions=[]
    for arm in range(2):
        relative=np.linalg.inv(transform)@np.linalg.inv(anchors[arm])@targets[arm]@transform
        actions.extend([mat_to_pose10d(relative),widths[:,arm:arm+1]])
    return np.concatenate(actions,axis=1).astype(np.float32)


def controller_action(env,targets,widths):
    current=poses(env);controls=[];clipped=0
    for arm,robot in enumerate(env.robots):
        position=(targets[arm][:3,3]-current[arm][:3,3])/.05
        rotation=Rotation.from_matrix(targets[arm][:3,:3]@current[arm][:3,:3].T).as_rotvec()/.5
        raw=np.r_[position,rotation];clipped+=int(np.any(np.abs(raw)>1))
        # Robotiq's action integrates an opening/closing velocity, not a width.
        # Use measured pad separation to servo the UMI physical width target.
        left=env.sim.model.geom_name2id(robot.gripper.important_geoms['left_fingerpad'][0])
        right=env.sim.model.geom_name2id(robot.gripper.important_geoms['right_fingerpad'][0])
        # Pad-center distance includes the two pads and is ~.110m fully open,
        # ~.015m closed. Map that measured interval to the policy's .088m width.
        width=np.clip((np.linalg.norm(env.sim.data.geom_xpos[left]-env.sim.data.geom_xpos[right])-.015)/(.110-.015),0,1)*.088
        desired=np.clip(widths[arm],0,.088)
        grip=0.0 if abs(width-desired)<.002 else float(np.sign(width-desired))
        controls.extend([*np.clip(raw,-1,1),grip])
    return np.array(controls),clipped
