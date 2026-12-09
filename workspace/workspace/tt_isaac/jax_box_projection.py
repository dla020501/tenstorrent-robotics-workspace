"""Primal active-set projection in a full articulated positive mass metric.

Bounded coordinates are fixed only inside the optimization subproblem. Every
free coordinate, including the floating bases, is solved with the full metric.
The final coupled physical solve must independently satisfy force equilibrium.
"""
import numpy as np


def functions(nv,dofs,limits,tolerance=1e-7):
    import jax
    import jax.numpy as jp
    bound=np.zeros(nv,dtype=bool);bound[dofs]=True
    magnitude=np.zeros(nv,dtype='float32');magnitude[dofs]=limits
    bound=jp.asarray(bound);magnitude=jp.asarray(magnitude)
    def initial(velocity):
        signs=jp.where(bound&(velocity>magnitude),1.,jp.where(bound&(velocity<-magnitude),-1.,0.))
        result=jp.where(signs!=0,signs*magnitude,velocity)
        return result,signs
    def iterate(original,metric,current,signs):
        blocked=signs!=0;free=~blocked
        gradient=metric@(current-original)
        diagonal=jp.sum(metric*jp.eye(nv),axis=1)
        # The free solve subtracts two FP32 velocity vectors. At a stationary
        # point its last ulp must not prevent releasing a wrong active row.
        # Final physical force balance is checked separately by the outer solve.
        resolution=tolerance+8*jp.finfo(jp.float32).eps*jp.maximum(1.,jp.maximum(jp.max(jp.abs(current)),jp.max(jp.abs(original))))
        free_error=jp.max(jp.abs(gradient)*free/diagonal)
        wrong_multiplier=jp.maximum(signs*gradient/diagonal,0.)
        bad=jp.max(wrong_multiplier)
        done=(free_error<resolution)&(bad<resolution)
        release=(free_error<resolution)&(bad>=resolution)
        # Jacobi scaling avoids solving a badly scaled articulated submatrix.
        matrix=metric*free[:,None]*free[None,:]+blocked[:,None]*jp.eye(nv)
        scale=1/jp.sqrt(jp.sum(matrix*jp.eye(nv),axis=1))
        scaled=scale[:,None]*matrix*scale[None,:]
        factor=jax.scipy.linalg.cho_factor(scaled)
        direction=scale*jax.scipy.linalg.cho_solve(factor,-scale*gradient*free)
        # Refine this small SPD solve using its full-precision residual.
        residual=-gradient*free-matrix@direction
        direction=direction+scale*jax.scipy.linalg.cho_solve(factor,scale*residual)
        direction=direction*free
        moving=bound&free&(jp.abs(direction)>1e-12)
        denominator=jp.where(moving,direction,1.)
        target=jp.where(direction>0,magnitude,-magnitude)
        ratios=jp.where(moving,(target-current)/denominator,2.)
        alpha=jp.clip(jp.min(ratios),0.,1.)
        endpoint=current+alpha*direction
        hit=(jp.arange(nv)==jp.argmin(ratios))&(alpha<1.)
        next_signs=jp.where(hit,jp.where(direction>0,1.,-1.),signs)
        endpoint=jp.where(hit,next_signs*magnitude,endpoint)
        released=jp.arange(nv)==jp.argmax(wrong_multiplier)
        next_signs=jp.where(release,jp.where(released,0.,signs),next_signs)
        endpoint=jp.where(release|done,current,endpoint)
        next_signs=jp.where(done,signs,next_signs)
        return endpoint,next_signs,done.astype(jp.uint32),jp.maximum(free_error,bad)
    return initial,iterate
