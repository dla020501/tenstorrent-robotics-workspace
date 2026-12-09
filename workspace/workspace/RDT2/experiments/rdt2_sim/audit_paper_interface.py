"""Independent published-code oracle for camera order and relative pose decoding."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from utils import preprocess_data_from_umi
from data.umi.pose_util import mat_to_pose,mat_to_pose10d,pose_to_mat
from deploy.umi.real_world.real_inference_util import convert_policy_to_tcp_space,get_real_umi_action
from experiments.rdt2_sim.bridge import decode_chunk


def main():
    right=torch.zeros(1,8,8,3,dtype=torch.uint8);right[...,0]=255
    left=torch.zeros_like(right);left[...,2]=255
    result=preprocess_data_from_umi({'meta':{'num_camera':2},'obs':{'camera0_rgb':right,'camera1_rgb':left},'instruction':'Test.'})
    assert torch.equal(result['images'][0],left[0]) and torch.equal(result['images'][1],right[0])
    rng=np.random.default_rng(20261108);maximum=0.
    for case in range(100):
        anchors=[];env_obs={};parts=[]
        for arm in range(2):
            anchor=np.eye(4);anchor[:3,:3]=Rotation.random(random_state=rng).as_matrix();anchor[:3,3]=rng.uniform(-1,1,3)
            anchors.append(anchor);pose=mat_to_pose(anchor)
            env_obs[f'robot{arm}_eef_pos']=pose[None,:3];env_obs[f'robot{arm}_eef_rot_axis_angle']=pose[None,3:]
            relative=np.tile(np.eye(4),(24,1,1));relative[:,:3,:3]=Rotation.from_rotvec(rng.normal(0,.3,(24,3))).as_matrix()
            relative[:,:3,3]=rng.normal(0,.03,(24,3))
            parts.extend([mat_to_pose10d(relative),rng.uniform(0,.088,(24,1))])
        actions=np.concatenate(parts,axis=1)
        decoded=decode_chunk(anchors,actions)
        official=get_real_umi_action(convert_policy_to_tcp_space(actions),env_obs,action_pose_repr='relative')
        for arm in range(2):
            expected=pose_to_mat(official[:,arm*7:arm*7+6])
            maximum=max(maximum,float(np.max(np.abs(expected-decoded[arm]))))
            np.testing.assert_allclose(expected,decoded[arm],atol=1e-10,rtol=1e-10)
    paths=[Path(__file__),Path('utils.py'),Path('deploy/umi/real_world/real_inference_util.py'),Path('data/umi/common/pose_repr_util.py'),Path('experiments/rdt2_sim/bridge.py')]
    report={'passed':True,'scope':__doc__,'cpu_only':True,'camera_order_confirmed':[1,0],
        'camera_test':'Official preprocess_data_from_umi maps camera1(left,blue) before camera0(right,red)',
        'historical_sim_camera_order':[0,1],'historical_sim_camera_contract_passed':False,
        'pose_decode_cases':100,'poses_compared':4800,'maximum_matrix_absolute_error':maximum,
        'pose_decode_matches_official_functions':True,
        'not_checked':['Actual contact geometry equivalence','Task success','All camera intrinsics and extrinsics'],
        'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths}}
    root=Path('/data/s2/minseok/rdt2-assets/evidence/paper_cpu_20261108')
    (root/'paper_interface_oracle.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
