"""서 있는 상자와 옆/뒤로 누운 상자의 root 높이를 실제 이격과 구분한다."""
import itertools
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from decplm_mujoco.experiments.audit_payload_clearance import lowest_corner_heights,payload_corners
from decplm_mujoco.paths import OUTPUTS


@pytest.mark.parametrize('rotation,root_height,expected',[
    ([0,0,0],.12,.12),([0,0,180],.12,.12),
    ([90,0,0],.1905,0.),([0,90,0],.2667,0.),([180,0,0],.7,0.)])
def test_root_height_does_not_imply_payload_is_off_the_ground(rotation,root_height,expected):
    corners=np.array(list(itertools.product([-.2667,.2667],[-.1905,.1905],[0.,.7])))
    q=Rotation.from_euler('xyz',rotation,degrees=True).as_quat()[[3,0,1,2]]
    actual=lowest_corner_heights([root_height],[q],corners)
    assert actual[0]==pytest.approx(expected,abs=1e-12)


def test_geometry_is_read_from_the_actual_frozen_usd_evaluation_scene():
    path=OUTPUTS/'reproduction/native_contract_v3_runtime_snapshot/evaluation-scene.usdc'
    if not path.exists():pytest.skip('실제 보존 평가 장면이 필요한 검사')
    corners=payload_corners(path)
    np.testing.assert_allclose(corners.min(axis=0),[-.2667,-.1905,0.],atol=1e-7)
    np.testing.assert_allclose(corners.max(axis=0),[.2667,.1905,.7],atol=1e-7)
