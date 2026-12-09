"""Variable TGS position/velocity phases for the complete original scene.

Counts are explicit inputs. This supplies scheduling/advancement primitives,
not PhysX island batching or recursive articulation equivalence.
"""
import numpy as np
import jax.numpy as jp


def phase(counts, total_dt, iteration):
    """counts=[position,velocity]; velocity sweeps never advance the pose.

    The caller validates positive position counts and nonnegative velocity
    counts before dispatch. The elapsed time remains at totalDt during the
    final velocity sweeps. Normal penetration bias is then clamped at zero,
    as in pinned DynamicsTGSContext::iterativeSolveIsland.
    """
    position = (iteration >= 0) & (iteration < counts[0])
    velocity = (iteration >= counts[0]) & (iteration < jp.sum(counts))
    sub_dt = total_dt.reshape(()) / counts[0]
    elapsed = jp.minimum(jp.maximum(iteration, 0.), counts[0]) * sub_dt
    bias = 2. / jp.sqrt(counts[0])
    return dict(
        active=(position | velocity).astype(jp.uint32),
        position=position.astype(jp.uint32),
        velocity=velocity.astype(jp.uint32),
        last_position=(position & (iteration == counts[0]-1.)).astype(jp.uint32),
        advance_dt=jp.where(position, sub_dt, 0.),
        elapsed=elapsed,
        normal_min_penetration=jp.where(velocity, 0., -np.finfo(np.float32).max),
        joint_settings=jp.stack((sub_dt, bias, elapsed, velocity.astype(jp.float32))),
    )


def advance_function(model):
    from mujoco.mjx._src import forward
    if (model.nv, model.nq) != (54, 57) or model.na:
        raise ValueError('Require the full original 54-DoF/57-position scene')
    joint_types = tuple(int(value) for value in model.jnt_type)

    def advance(qpos, qvel, time, motion, dt):
        step = dt.reshape(())
        candidate = forward._integrate_pos(joint_types, qpos, qvel, step)
        # Quaternion normalization at dt=0 can still change bits. Preserve the
        # exact position and motion buffers during the velocity phase.
        return (jp.where(step > 0, candidate, qpos), time + step,
                jp.where(step > 0, motion + qvel * step, motion))
    return advance
