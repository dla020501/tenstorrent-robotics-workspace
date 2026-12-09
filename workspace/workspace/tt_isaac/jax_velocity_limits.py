"""Coupled joint-speed impulses in the articulated mass metric.

The projection minimizes (v-v_free).T M (v-v_free)/2 subject to the authored
joint-speed bounds. Only bounded joint rows receive impulses; floating-base
and other joint velocities respond through inverse mass. This is a sequential
impulse integration scheme, not a claim of PhysX solver equivalence.
"""
import numpy as np

POLICY='coupled-mass-metric-joint-speed-v1'


def source_limits(model):
    """Effective original arm overrides and the source leg actuator limit."""
    import ast
    import mujoco
    from .storage import ROOT
    from .decplm_actuator_audit import effective_arm_values,TASK,numeric
    root=ROOT/'Decentralized-Pinch-Lift-Move'
    arm=effective_arm_values((root/TASK).read_text())['velocity_limit_sim']
    asset=root/'drail_extensions/drail_extensions/research_bikram/assets/go2_d1.py'
    tree=ast.parse(asset.read_text());leg=[]
    for node in ast.walk(tree):
        if not isinstance(node,ast.Call) or ast.unparse(node.func).split('.')[-1]!='DCMotorCfg':continue
        values={arg.arg:arg.value for arg in node.keywords}
        if 'velocity_limit_sim' in values:leg.append(numeric(values['velocity_limit_sim']))
    if len(leg)!=1:raise ValueError('Expected one original leg motor speed limit')
    dofs=[];limits=[];names=[]
    for i in range(model.nu):
        name=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_ACTUATOR,i)
        joint=int(model.actuator_trnid[i,0])
        if int(model.jnt_type[joint])!=3:raise ValueError('Original speed bounds require hinge actuators')
        dofs.append(int(model.jnt_dofadr[joint]));limits.append(arm if '/arm_' in name else leg[0]);names.append(name)
    if len(dofs)!=36 or len(set(dofs))!=36:raise ValueError('Expected original 36 distinct actuated DOFs')
    return np.asarray(dofs,dtype='int32'),np.asarray(limits,dtype='float32'),names


def response(mass,dofs):
    import jax
    import jax.numpy as jnp
    selector=jnp.asarray(np.eye(mass.shape[0],dtype='float32')[dofs].T)
    return jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(mass),selector)


def sweep(free_velocity,impulse,inverse_columns,dofs,limits,tolerance=2e-6):
    """One dual-coordinate sweep; relax old impulses as other rows change.

    Repeatedly clipping v_i without accounting for its previous impulse is
    not the mass-metric optimum when several constrained joints are coupled.
    """
    import jax.numpy as jnp
    velocity=free_velocity+inverse_columns@impulse
    pieces=[]
    for index,dof in enumerate(dofs):
        diagonal=inverse_columns[int(dof),index]
        unimpulsed=velocity[int(dof)]-diagonal*impulse[index]
        next_impulse=(jnp.clip(unimpulsed,-limits[index],limits[index])-unimpulsed)/diagonal
        velocity=velocity+inverse_columns[:,index]*(next_impulse-impulse[index])
        pieces.append(next_impulse)
    impulse=jnp.stack(pieces)
    # Reconstruct from the fixed unconstrained velocity. Incremental velocity
    # updates across many sweeps otherwise accumulate spurious momentum.
    velocity=free_velocity+inverse_columns@impulse
    # Coordinate fixed-point residual includes complementarity as well as
    # bound violations, so a feasible but incorrect impulse cannot pass.
    residuals=[]
    for index,dof in enumerate(dofs):
        unimpulsed=velocity[int(dof)]-inverse_columns[int(dof),index]*impulse[index]
        residuals.append(jnp.abs(velocity[int(dof)]-jnp.clip(unimpulsed,-limits[index],limits[index])))
    residual=jnp.max(jnp.stack(residuals))
    return velocity,impulse,(residual<tolerance).astype(jnp.uint32),residual


def functions(model):
    import jax.numpy as jnp
    dofs,limits,_=source_limits(model)
    def needed(velocity):
        return (jnp.any(jnp.abs(velocity[jnp.asarray(dofs)])>jnp.asarray(limits)).astype(jnp.uint32),)
    def columns(mass):return (response(mass,dofs),)
    def iterate(velocity,impulse,inverse_columns):return sweep(velocity,impulse,inverse_columns,dofs,jnp.asarray(limits))
    return {'needed':needed,'response':columns,'sweep':iterate},dofs,limits


def limited_advance(model,data,velocity,impulse,inverse_columns,dofs):
    """Advance poses using constrained velocity and record reaction forces."""
    import jax.numpy as jnp
    from mujoco.mjx._src import forward
    correction=inverse_columns@impulse
    generalized=jnp.asarray(np.eye(model.nv,dtype='float32')[dofs].T)@impulse
    acceleration=data.qacc+correction/model.opt.timestep
    updated=data.replace(qvel=velocity,qacc=acceleration,qacc_warmstart=acceleration,
                         qfrc_constraint=data.qfrc_constraint+generalized/model.opt.timestep)
    # qvel is already integrated. Zero additional acceleration avoids a
    # subtract/divide/multiply round trip at an active speed bound.
    return forward._advance(model,updated,updated.act_dot,jnp.zeros_like(velocity))


def predict_velocity(model,data):
    """Original MJX implicit velocity solve, before position integration."""
    import jax
    from mujoco.mjx._src import derivative,support
    qderiv=derivative.deriv_smooth_vel(model,data);acceleration=data.qacc
    if qderiv is not None:
        mass=support.full_m(model,data) if support.is_sparse(model) else data.qM
        effective=mass-model.opt.timestep*qderiv
        acceleration=jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(effective),data.qfrc_smooth+data.qfrc_constraint)
    return data.replace(qvel=data.qvel+acceleration*model.opt.timestep)
