"""Partition complete-scene MJX stages with explicit mutable model tensors.

Structure, geometry and indexing stay fixed. Only named floating-point model
arrays become runtime inputs; dependency analysis retains exactly the parameters
and Data arrays required by each stage. This module does not open an NPU.
"""
import math


class ParameterizedStage:
    def __init__(self,name,model,template,function,parameter_fields):
        import jax
        import jax.numpy as jp
        from jax._src.interpreters import partial_eval
        fields=tuple(sorted(parameter_fields))
        if not fields or len(set(fields))!=len(fields):
            raise ValueError('Provide unique mutable model array names')
        parameters={field:getattr(model,field) for field in fields}
        if any(not hasattr(x,'dtype') or not jp.issubdtype(x.dtype,jp.floating) or not x.size
               for x in parameters.values()):
            raise ValueError('Mutable model inputs must be nonempty floating-point arrays')
        self.fields=fields;self.name=name
        leaves,self.tree=jax.tree_util.tree_flatten(template)
        parameter_leaves,_=jax.tree_util.tree_flatten(parameters)
        if len(parameter_leaves)!=len(fields):
            raise ValueError('Each mutable model field must be one array')
        self.parameter_shapes={key:tuple(value.shape) for key,value in parameters.items()}
        self.data_shapes=[tuple(value.shape) for value in leaves]
        count=len(fields)
        closed=jax.make_jaxpr(lambda p,d:function(model.replace(**p),d))(parameters,template)
        if len(closed.jaxpr.outvars)!=len(leaves):
            raise ValueError(f'{name}: stage changed the Data tree')
        self.outputs=[i for i,(out,original) in enumerate(zip(closed.jaxpr.outvars,closed.jaxpr.invars[count:]))
                      if out is not original and math.prod(out.aval.shape)>0]
        selected=[i in self.outputs for i in range(len(leaves))]
        self.program,constants_used,inputs_used=partial_eval.dce_jaxpr_consts(closed.jaxpr,selected)
        self.constants=[value for value,used in zip(closed.consts,constants_used) if used]
        combined=[*parameter_leaves,*leaves]
        self.program_inputs=[i for i,used in enumerate(inputs_used) if used]
        self.inputs=[i for i in self.program_inputs if combined[i].size]
        self.empty_inputs={i:combined[i] for i in self.program_inputs if not combined[i].size}
        self.info={'name':name,'parameter_fields':fields,
            'inputs':[{'parameter':fields[i]} if i<count else {'data_leaf':i-count} for i in self.inputs],
            'output_leaves':self.outputs,'operations':len(self.program.eqns),
            'input_shapes':[list(combined[i].shape) for i in self.inputs],
            'output_shapes':[list(out.aval.shape) for out in self.program.outvars]}

    def arguments(self,parameters,data):
        import jax
        if set(parameters)!=set(self.fields):raise ValueError('Mutable model parameter names changed')
        if any(tuple(parameters[k].shape)!=self.parameter_shapes[k] for k in self.fields):
            raise ValueError('Mutable model parameter shape changed')
        leaves,tree=jax.tree_util.tree_flatten(data)
        if tree!=self.tree or [tuple(x.shape) for x in leaves]!=self.data_shapes:
            raise ValueError(f'{self.name}: mismatched complete-scene Data layout')
        combined=[*[parameters[k] for k in self.fields],*leaves]
        return [combined[i] for i in self.inputs]

    def function(self,*values):
        from jax import core
        arguments=dict(zip(self.inputs,values));arguments.update(self.empty_inputs)
        return core.eval_jaxpr(self.program,self.constants,*[arguments[i] for i in self.program_inputs])

    def run_cpu(self,parameters,data):
        import jax
        values=self.arguments(parameters,data)
        if not hasattr(self,'cpu_function'):self.cpu_function=jax.jit(self.function,backend='cpu')
        outputs=self.cpu_function(*values)
        leaves,_=jax.tree_util.tree_flatten(data)
        for index,value in zip(self.outputs,outputs):leaves[index]=value
        return jax.tree_util.tree_unflatten(self.tree,leaves)

    def run_batch_cpu(self,parameters,states):
        import jax
        import jax.numpy as jp
        if not states or len(parameters)!=len(states):raise ValueError('One parameter set per full scene is required')
        arguments=[self.arguments(p,d) for p,d in zip(parameters,states)]
        inputs=[jp.stack(values) for values in zip(*arguments)]
        if not hasattr(self,'batch_function'):
            self.batch_function=jax.jit(jax.vmap(self.function),backend='cpu')
        outputs=self.batch_function(*inputs)
        result=[]
        for row,state in enumerate(states):
            leaves,_=jax.tree_util.tree_flatten(state)
            for index,value in zip(self.outputs,outputs):leaves[index]=value[row]
            result.append(jax.tree_util.tree_unflatten(self.tree,leaves))
        return result
