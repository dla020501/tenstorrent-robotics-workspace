"""Combine contact/limit and mass terms without rounding to FP32."""
from .mujoco_dd_change_graph import Graph
def build():
 g=Graph();contact=g.input('contact');limit=g.input('limit');linear=g.input('linear');quadratic=g.input('quadratic');alpha=g.input('alpha');half=g.const(.5)
 return g,[g.add(g.add(contact,limit),g.add(g.mul(alpha,linear),g.mul(g.mul(half,g.mul(alpha,alpha)),quadratic)))]
