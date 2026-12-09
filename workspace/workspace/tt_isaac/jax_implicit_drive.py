"""Torque-bounded implicit PD drives as a convex endpoint potential.

Unlike clipping the current torque then adding an unbounded implicit damping
response, the derivative of this potential is bounded at the solved endpoint.
Contact and speed constraints must be solved in the same articulated system.
"""
import numpy as np

POLICY='bounded-implicit-endpoint-drive-v1'


def specification(model):
    import mujoco
    actuators=[];dofs=[];positions=[];stiffness=[];damping=[];maximum=[]
    for act in range(model.nu):
        name=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_ACTUATOR,act)
        if '/arm_' not in name:continue
        joint=int(model.actuator_trnid[act,0])
        if int(model.jnt_type[joint])!=3 or not np.array_equal(model.actuator_gear[act],[1,0,0,0,0,0]):
            raise ValueError('Expected original direct hinge arm drives')
        kp=float(model.actuator_gainprm[act,0]);kd=float(-model.actuator_biasprm[act,2])
        lo,hi=model.actuator_forcerange[act]
        if kp<=0 or kd<0 or model.actuator_biasprm[act,1]!=-kp or not model.actuator_forcelimited[act] or lo!=-hi or hi<=0:
            raise ValueError('Original arm actuator parameters changed')
        actuators.append(act);dofs.append(int(model.jnt_dofadr[joint]));positions.append(int(model.jnt_qposadr[joint]))
        stiffness.append(kp);damping.append(kd);maximum.append(float(hi))
    if len(dofs)!=12 or len(set(dofs))!=12:raise ValueError('Expected twelve original arm drives')
    return {'actuators':np.asarray(actuators,dtype='int32'),'dofs':np.asarray(dofs,dtype='int32'),
            'positions':np.asarray(positions,dtype='int32'),'stiffness':np.asarray(stiffness,dtype='float32'),
            'damping':np.asarray(damping,dtype='float32'),'maximum':np.asarray(maximum,dtype='float32'),
            'selector':np.eye(model.nv,dtype='float32')[:,dofs],'dt':float(model.opt.timestep)}


def inputs(spec,qpos,qvel,ctrl,smooth_force):
    """Remove the old instantaneous arm force; return endpoint drive intercept."""
    import jax.numpy as jp
    kp=jp.asarray(spec['stiffness']);kd=jp.asarray(spec['damping'])
    v=qvel[jp.asarray(spec['dofs'])]
    error=ctrl[jp.asarray(spec['actuators'])]-qpos[jp.asarray(spec['positions'])]
    current=jp.clip(kp*error-kd*v,-jp.asarray(spec['maximum']),jp.asarray(spec['maximum']))
    without=smooth_force-jp.asarray(spec['selector'])@current
    coefficient=kd+spec['dt']*kp
    intercept=kp*error-coefficient*v
    return without,intercept


def terms(spec,intercept,acceleration):
    """Potential, generalized motor torque, and its positive Hessian diagonal."""
    import jax.numpy as jp
    coefficient=jp.asarray(spec['damping'])+spec['dt']*jp.asarray(spec['stiffness'])
    raw=intercept-coefficient*spec['dt']*acceleration[jp.asarray(spec['dofs'])]
    maximum=jp.asarray(spec['maximum']);absolute=jp.abs(raw)
    # Huber potential in raw force, scaled so its acceleration gradient is
    # exactly minus the final torque; no extra force may appear in integration.
    potential=.5*jp.minimum(absolute,maximum)**2+maximum*jp.maximum(absolute-maximum,0.)
    torque=jp.clip(raw,-maximum,maximum)
    curvature=spec['dt']*coefficient*(absolute<maximum)
    selector=jp.asarray(spec['selector'])
    return jp.sum(potential/(coefficient*spec['dt'])),selector@torque,selector@curvature


def cost_change(spec,intercept,acceleration,candidate):
    """Stable drive potential difference, including saturation transitions."""
    import jax.numpy as jp
    coefficient=jp.asarray(spec['damping'])+spec['dt']*jp.asarray(spec['stiffness'])
    dofs=jp.asarray(spec['dofs']);maximum=jp.asarray(spec['maximum'])
    before=intercept-coefficient*spec['dt']*acceleration[dofs]
    delta=-coefficient*spec['dt']*(candidate[dofs]-acceleration[dofs])
    after=before+delta
    def huber(value):
        absolute=jp.abs(value)
        return .5*jp.minimum(absolute,maximum)**2+maximum*jp.maximum(absolute-maximum,0.)
    difference=huber(after)-huber(before)
    difference=jp.where((before>maximum)&(after>maximum),maximum*delta,difference)
    difference=jp.where((before<-maximum)&(after<-maximum),-maximum*delta,difference)
    difference=jp.where((jp.abs(before)<=maximum)&(jp.abs(after)<=maximum),.5*delta*(2*before+delta),difference)
    return jp.sum(difference/(coefficient*spec['dt']))
