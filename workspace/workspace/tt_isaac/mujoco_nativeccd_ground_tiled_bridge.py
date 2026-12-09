"""Same exact force expansion with a tile-layout zero constant for TTNN concat."""
import hashlib
import numpy as np
from .mujoco_nativeccd_ground_bridge import program as original_program
from .decplm_parameter_world import digest


def program(kind,graph,utils,info,world):
    if kind!='expand':return original_program(kind,graph,utils,info,world)
    from .decplm_world import Program
    result=Program(graph,utils);original=result.module._main;tt=world.ttnn
    zero=tt.to_layout(world.upload(np.zeros(info['force_tail_rows'],dtype='float32')),tt.TILE_LAYOUT)
    def wrapped(values):
        output=original(values)
        return [tt.concat([output[0],zero],dim=0)]
    result.module._main=wrapped
    result.graph_sha256=hashlib.sha256((result.graph_sha256+digest(__file__)).encode()).hexdigest()
    return result
