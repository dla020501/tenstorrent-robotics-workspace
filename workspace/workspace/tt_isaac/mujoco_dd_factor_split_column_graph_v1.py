"""Native DD Cholesky square root, inverse and column scaling block."""
from .mujoco_dd_change_graph import Graph

def build():
 g=Graph();num=g.input('numerator');diagonal=g.input('diagonal');pivot=g.input('pivot');g.zero=g.const(0.);g.one=g.const(1.);floor=g.const(1e-15)
 safe=g.choose(g.lt(diagonal,floor),floor,diagonal);root=g.sqrt(safe);inverse=g.div(g.one,root);column=g.mul(num,inverse)
 return g,[g.choose(pivot,root,column)]
