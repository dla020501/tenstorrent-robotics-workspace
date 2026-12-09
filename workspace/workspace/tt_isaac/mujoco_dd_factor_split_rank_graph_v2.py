"""DD rank-one arithmetic; integer writer preserves untouched entries."""
from .mujoco_dd_change_graph import Graph
def build():
 g=Graph();a,li,lj=[g.input(n) for n in ('a','li','lj')];return g,[g.sub(a,g.mul(li,lj))]
