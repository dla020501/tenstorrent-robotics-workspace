"""Task evidence from synchronized NPU geometry, including payload rotation."""
import numpy as np

SUCCESS_CONTRACT='payload-box-lowest-corner-and-center-v1'


def box_metrics(center,rotation,half_size,body_origin):
    center=np.asarray(center);rotation=np.asarray(rotation).reshape(3,3)
    half_size=np.asarray(half_size);body_origin=np.asarray(body_origin)
    bottom=float(center[2]-np.abs(rotation[2])@half_size)
    return {'box_bottom_height':bottom,'box_origin_height':float(body_origin[2]),
            'box_xy':center[:2].tolist(),'box_origin_xy':body_origin[:2].tolist()}


def payload_metrics(env):
    # These poses already came from the NPU's kinematics. No host FK, geometry
    # collision query, force solve or physical state update happens here.
    geom=env.model.geom('payload_box').id
    if int(env.model.geom_type[geom])!=6:raise ValueError('Payload evidence requires the original box geometry')
    data=env.data[0]
    return box_metrics(data.geom_xpos[geom],data.geom_xmat[geom],env.model.geom_size[geom],data.xpos[env.box_id])


def restore_success(metadata,initial_center_xy):
    if metadata.get('success_contract')==SUCCESS_CONTRACT:
        return np.asarray(metadata['origin_xy']),float(metadata['held_seconds']),dict(metadata['success']),False
    # Old checkpoints measured a root point, which rises when a box tips while
    # still on the floor. Keep their physical state, never inherit lift/move
    # credit or its continuity timer. The new center origin is the actual
    # nominal initial geometry, before restoring the saved physical state.
    success={'pinch_success':bool(metadata['success']['pinch_success']),
             'lift_success':False,'move_success':False,'task_success':False}
    return np.asarray(initial_center_xy),0.,success,True
