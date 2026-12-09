"""Runtime actuator gains for the original controller and bounded joint solve.

The nominal worker's functions remain unchanged. These functions accept reset
gain tensors and reuse the original coupled contact/drive/speed law.
"""
import numpy as np

POLICY='decplm-parameterized-mechanics-v1'


def controller_function(spec):
    import jax.numpy as jp
    def controller(qpos,velocity,upper,lower,leg_stiffness,leg_damping):
        result=[]
        for joint in spec:
            agent=joint['agent'];index=joint['action']
            if joint['arm']:
                value=jp.clip(joint['home']+.5*upper[agent,3+index],*joint['bounds'])
            else:
                speed=velocity[joint['v']]
                requested=leg_stiffness[agent,index]*(joint['home']+.25*lower[agent,index]-qpos[joint['q']])-leg_damping[agent,index]*speed
                positive=jp.clip(23.5*(1-speed/30.),0.,23.5)
                negative=jp.clip(-23.5*(1+speed/30.),-23.5,0.)
                value=jp.clip(requested,negative,positive)
            result.append(value)
        return (jp.stack(result),)
    return controller


def controller_reference(spec,qpos,velocity,upper,lower,leg_stiffness,leg_damping):
    """Scalar float64 motor envelope, including both back-EMF directions."""
    values=[]
    for joint in spec:
        agent,index=joint['agent'],joint['action']
        if joint['arm']:
            value=min(joint['bounds'][1],max(joint['bounds'][0],joint['home']+.5*float(upper[agent,3+index])))
        else:
            speed=float(velocity[joint['v']])
            demand=float(leg_stiffness[agent,index])*(joint['home']+.25*float(lower[agent,index])-float(qpos[joint['q']]))-float(leg_damping[agent,index])*speed
            hi=min(23.5,max(0.,23.5*(1-speed/30.)))
            lo=max(-23.5,min(0.,-23.5*(1+speed/30.)))
            value=min(hi,max(lo,demand))
        values.append(value)
    return np.asarray(values,dtype='float64')


def coupled_functions(model,state,spec,dofs,limits):
    from .jax_coupled_drive import functions
    def bind(name):
        def kernel(stiffness,damping,*values):
            dynamic={**spec,'stiffness':stiffness,'damping':damping}
            return functions(model,state,dynamic,dofs,limits)[name](*values)
        return kernel
    return {name:bind(name) for name in ('prepare','proposal','line')}
