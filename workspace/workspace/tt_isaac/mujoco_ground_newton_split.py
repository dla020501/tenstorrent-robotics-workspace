"""The original 70-contact ground equations around the 54x54 device solve."""
from types import SimpleNamespace
import numpy as np
from .mujoco_newton_split import matrix_gradient,search


def programs(model):
    def state(mass,smooth,free,friction,jac,weight,target):
        return SimpleNamespace(ne=0,nf=0,nl=36,ncon=70,nefc=246,
            qM=mass,qfrc_smooth=smooth,qacc_smooth=free,efc_J=jac,efc_D=weight,efc_aref=target,
            contact=SimpleNamespace(dim=np.full(70,3),efc_address=np.arange(70)*3+36,friction=friction))
    def linear(acceleration,*values):return matrix_gradient(model,state(*values),acceleration)
    def advance(direction,acceleration,*values):return search(model,state(*values),acceleration,direction)
    return linear,advance
