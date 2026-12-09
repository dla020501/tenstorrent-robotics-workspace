"""Masked DD rank-one update using a precomputed Cholesky column."""
from .mujoco_dd_change_graph import Graph
def build():
 g=Graph();a,li,lj,trailing,column=[g.input(n) for n in ('a','li','lj','trailing','column')]
 update=g.sub(a,g.mul(li,lj));return g,[g.choose(column,li,g.choose(trailing,update,a))]
