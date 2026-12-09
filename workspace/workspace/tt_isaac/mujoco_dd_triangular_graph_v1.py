"""One vectorized DD forward/backward elimination step."""
from .mujoco_dd_change_graph import Graph
def build():
 g=Graph();a,b,diagonal,coefficient,update,pivot=[g.input(n) for n in ('a','b','diagonal','coefficient','update','pivot')];g.zero=g.const(0.);g.one=g.const(1.)
 value=g.div(b,diagonal);out=g.choose(update,g.sub(a,g.mul(coefficient,value)),a);return g,[g.choose(pivot,value,out)]
