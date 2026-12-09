"""Stable unilateral limit cost change, including target and alpha operations."""
from .mujoco_dd_change_graph import Graph

def build():
 g=Graph();ja=g.input('jac_acc');target=g.input('target');jd=g.input('jac_direction');weight=g.input('weight');alpha=g.input('alpha')
 g.zero=g.const(0.);half=g.const(.5)
 value=g.sub(ja,target);delta=g.mul(alpha,jd);following=g.add(value,delta)
 old_negative=g.lt(value,g.zero);new_negative=g.lt(following,g.zero)
 before=g.choose(old_negative,value,g.zero);after=g.choose(new_negative,following,g.zero)
 change=g.choose(g.mul(old_negative,new_negative),delta,g.sub(after,before))
 return g,[g.mul(g.mul(half,weight),g.mul(change,g.add(g.add(before,before),change)))]
