"""Partition real MJX Data updates into programs with only live array inputs.

The equation graph determines dependencies. No manually omitted physics fields
or host-calculated intermediate dynamics are substituted.
"""
import math


class DataStage:
    def __init__(self,name,model,template,function):
        import jax
        from jax._src.interpreters import partial_eval
        self.name=name
        leaves,self.tree=jax.tree_util.tree_flatten(template)
        closed=jax.make_jaxpr(lambda data:function(model,data))(template)
        if len(closed.jaxpr.outvars)!=len(leaves):
            raise ValueError(f'{name}: stage changed the Data tree')
        self.outputs=[i for i,(out,original) in enumerate(zip(closed.jaxpr.outvars,closed.jaxpr.invars))
                      if out is not original and math.prod(out.aval.shape)>0]
        selected=[i in self.outputs for i in range(len(leaves))]
        program,constants_used,inputs_used=partial_eval.dce_jaxpr_consts(closed.jaxpr,selected)
        self.program=program
        self.constants=[value for value,used in zip(closed.consts,constants_used) if used]
        self.program_inputs=[i for i,used in enumerate(inputs_used) if used]
        self.inputs=[i for i in self.program_inputs if leaves[i].size]
        self.empty_inputs={i:leaves[i] for i in self.program_inputs if not leaves[i].size}
        self.info={'name':name,'input_leaves':self.inputs,'output_leaves':self.outputs,
                   'operations':len(program.eqns),'input_shapes':[list(leaves[i].shape) for i in self.inputs],
                   'output_shapes':[list(program.outvars[i].aval.shape) for i in range(len(self.outputs))]}

    def function(self,*values):
        from jax import core
        arguments=dict(zip(self.inputs,values))
        arguments.update(self.empty_inputs)
        return core.eval_jaxpr(self.program,self.constants,*[arguments[i] for i in self.program_inputs])

    def run_cpu(self,data):
        import jax
        leaves,tree=jax.tree_util.tree_flatten(data)
        if tree!=self.tree:raise ValueError(f'{self.name}: mismatched Data tree')
        if not hasattr(self,'cpu_function'):self.cpu_function=jax.jit(self.function,backend='cpu')
        result=self.cpu_function(*[leaves[i] for i in self.inputs])
        for index,value in zip(self.outputs,result):leaves[index]=value
        return jax.tree_util.tree_unflatten(self.tree,leaves)


def verify_cpu():
    import os
    os.environ['JAX_PLATFORMS']='cpu'
    import jax
    import jax.numpy as jnp
    import mujoco
    from mujoco import mjx
    from mujoco.mjx._src import smooth,forward
    import numpy as np
    from .storage import DATA,now,write_json
    m=mujoco.MjModel.from_binary_path(str(DATA/'decplm'/'scene-mjx.mjb'))
    model=mjx.put_model(m);state=mjx.make_data(m)
    initial=np.load(DATA/'decplm'/'initial.npz')
    state=state.replace(qpos=jnp.asarray(initial['qpos'],dtype=jnp.float32),
                        qvel=jnp.asarray(initial['qvel'],dtype=jnp.float32),
                        ctrl=jnp.asarray(initial['ctrl'],dtype=jnp.float32))
    reference=state;stages=[]
    for fn in (smooth.kinematics,smooth.com_pos,smooth.crb,smooth.factor_m,smooth.transmission,
               forward.fwd_velocity,forward.fwd_actuation,forward.fwd_acceleration):
        stage=DataStage(fn.__name__,model,state,fn)
        expected=jax.jit(lambda d:fn(model,d),backend='cpu')(state)
        actual=stage.run_cpu(state)
        a,_=jax.tree_util.tree_flatten(actual);b,_=jax.tree_util.tree_flatten(expected)
        error=max(float(np.max(np.abs(np.asarray(a[i])-np.asarray(b[i])))) for i in stage.outputs)
        assert error<1e-4,(fn.__name__,error)
        stage.info['max_reference_error']=error
        stages.append(stage.info);state=actual
        print(fn.__name__,len(stage.inputs),len(stage.outputs),error,flush=True)
    write_json(DATA/'decplm'/'partition-cpu-verification.json',
               {'passed':True,'checked_at':now(),'stages':stages,'scope':'Automatic dependency partition of the actual articulated model; CPU verification only, contacts not included','task_success':False})


if __name__=='__main__':verify_cpu()
