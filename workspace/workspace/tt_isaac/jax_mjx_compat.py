"""Equation-preserving MJX rewrites for TT's supported StableHLO subset."""


def install_edge_pair_expansion():
    """Expand the original Cartesian edge pairs without dense gather masks.

    Adapts MuJoCo MJX 3.3.2 collision_convex._sat_gaussmap (Apache-2.0).
    Only its regular tile/repeat index gathers change; all SAT tests remain.
    """
    import ast
    import inspect
    import textwrap
    from mujoco.mjx._src import collision_convex as convex
    if getattr(convex._sat_gaussmap,'_tt_edge_expansion',False):return
    original=convex._sat_gaussmap
    tree=ast.parse(textwrap.dedent(inspect.getsource(original)))
    replacements={
        'normal_a_1':'jp.tile(edge_face_normals_a[:, 0], (edges_b.shape[0], 1))',
        'normal_a_2':'jp.tile(edge_face_normals_a[:, 1], (edges_b.shape[0], 1))',
        'normal_b_1':'jp.repeat(edge_face_normals_b[:, 0], edges_a.shape[0], axis=0)',
        'normal_b_2':'jp.repeat(edge_face_normals_b[:, 1], edges_a.shape[0], axis=0)',
        'edge_a_dir':'jp.tile(jax.vmap(math.normalize)(edges_a[:, 0] - edges_a[:, 1]), (edges_b.shape[0], 1))',
        'edge_b_dir':'jp.repeat(jax.vmap(math.normalize)(edges_b[:, 0] - edges_b[:, 1]), edges_a.shape[0], axis=0)',
    }
    changed=set()
    for node in tree.body[0].body:
        if not isinstance(node,ast.Assign) or len(node.targets)!=1:continue
        target=node.targets[0]
        if isinstance(target,ast.Name) and target.id in replacements:
            node.value=ast.parse(replacements[target.id],mode='eval').body;changed.add(target.id)
        elif isinstance(target,ast.Tuple):
            names=[getattr(x,'id',None) for x in target.elts]
            if names==['edges_a','edges_b']:
                # Keep the compact original edges. Expand endpoints directly,
                # avoiding a pair_count x 2 x 3 tiled intermediate.
                node.value=ast.parse('(edges_a, edges_b)',mode='eval').body;changed.add('edges_a,edges_b')
            elif names==['edge_a_pt','edge_a_pt_2']:
                node.value=ast.parse('(jp.tile(edges_a[:, 0], (edges_b.shape[0], 1)), jp.tile(edges_a[:, 1], (edges_b.shape[0], 1)))',mode='eval').body
                changed.add('edge_a_pt,edge_a_pt_2')
            elif names==['edge_b_pt','edge_b_pt_2']:
                node.value=ast.parse('(jp.repeat(edges_b[:, 0], edges_a.shape[0], axis=0), jp.repeat(edges_b[:, 1], edges_a.shape[0], axis=0))',mode='eval').body
                changed.add('edge_b_pt,edge_b_pt_2')
    expected=set(replacements)|{'edges_a,edges_b','edge_a_pt,edge_a_pt_2','edge_b_pt,edge_b_pt_2'}
    if changed!=expected:raise RuntimeError('Unexpected MJX edge-pair source; refuse partial rewrite')
    ast.fix_missing_locations(tree);ast.increment_lineno(tree,original.__code__.co_firstlineno-1)
    namespace=dict(convex.__dict__);exec(compile(tree,original.__code__.co_filename,'exec'),namespace)
    function=namespace['_sat_gaussmap'];function._tt_edge_expansion=True;function._tt_original=original
    convex._sat_gaussmap=function


def install():
    import jax.numpy as jnp
    import numpy as np
    from mujoco.mjx._src import math,smooth,passive
    install_edge_pair_expansion()

    def axis_angle_to_quat(axis,angle):
        # jnp.insert lowers to a scatter-add rejected by this TT compiler.
        # Concatenation produces the same [cos(a/2), axis*sin(a/2)] values.
        half=angle*.5
        return jnp.concatenate((jnp.cos(half).reshape(1),axis*jnp.sin(half)))

    math.axis_angle_to_quat=axis_angle_to_quat
    original_kinematics=smooth.kinematics

    def kinematics(model,data):
        result=original_kinematics(model,data)
        # The original batched quaternion writeback is an unsupported scatter.
        # Reassemble exactly the same normalized generalized positions instead.
        chunks=[]
        for joint,kind in enumerate(model.jnt_type):
            start=int(model.jnt_qposadr[joint])
            if kind==0:
                chunks.extend((data.qpos[start:start+3],math.normalize(data.qpos[start+3:start+7])))
            elif kind==1:
                chunks.append(math.normalize(data.qpos[start:start+4]))
            else:
                chunks.append(data.qpos[start:start+1])
        return result.replace(qpos=jnp.concatenate(chunks))

    smooth.kinematics=kinematics
    original_transmission=smooth.transmission

    def transmission(model,data):
        joints=model.actuator_trnid[:,0]
        if not (np.all(model.actuator_trntype==0) and np.all(np.isin(model.jnt_type[joints],[2,3]))):
            return original_transmission(model,data)
        gears=np.asarray(model.actuator_gear)[:,0]
        lengths=jnp.stack([data.qpos[int(model.jnt_qposadr[joint])]*gears[i]
                           for i,joint in enumerate(joints)])
        # Joint motors have a constant one-hot transmission Jacobian.
        moment=np.eye(model.nv,dtype=np.float32)[model.jnt_dofadr[joints]]*gears[:,None]
        return data.replace(actuator_length=lengths,actuator_moment=jnp.asarray(moment))

    smooth.transmission=transmission
    original_spring_damper=passive._spring_damper

    def spring_damper(model,data):
        if model.ntendon==0 and np.all(np.asarray(model.jnt_stiffness)==0):
            # decPLM uses motor PD drives, not passive joint springs.
            return -model.dof_damping*data.qvel
        return original_spring_damper(model,data)

    passive._spring_damper=spring_damper
    from .jax_contact_solver import install as install_contact_solver
    install_contact_solver()
