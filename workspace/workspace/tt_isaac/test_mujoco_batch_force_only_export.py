import ast
import pytest
from tt_isaac.mujoco_batch_force_only_export import prune

SOURCE='''
def _main(activations):
    a = activations[0]
    mass = activations[1]
    b = activations[2]
    force = ttnn.add(a, b)
    ttnn.deallocate(a, False)
    ttnn.deallocate(b, False)
    discarded = ttnn.multiply(mass, mass)
    ttnn.deallocate(mass, False)
    return [force, discarded]
'''


class Ops:
    def __init__(self):self.calls=[]
    def add(self,a,b):self.calls.append('add');return a+b
    def multiply(self,a,b):self.calls.append('multiply');return a*b
    def deallocate(self,a,flag):pass


def test_force_preserved_and_dead_inverse_input_removed():
    code,selection,stats=prune(SOURCE);ops=Ops();namespace={'ttnn':ops};exec(code,namespace)
    assert selection==[0,2] and namespace['_main']([3,7])==[10]
    assert ops.calls==['add'] and stats['after_statements']<stats['before_statements']
    assert 'mass' not in code and 'discarded' not in code


def test_shared_dependency_retained():
    source=SOURCE.replace('force = ttnn.add(a, b)','shared = ttnn.add(a, b)\n    force = ttnn.add(shared, b)').replace('ttnn.multiply(mass, mass)','ttnn.multiply(shared, mass)')
    code,_,_=prune(source);ops=Ops();namespace={'ttnn':ops};exec(code,namespace)
    assert namespace['_main']([3,7])==[17] and ops.calls==['add','add']


def test_only_live_deallocations_remain():
    code,_,_=prune(SOURCE)
    assert code.count('ttnn.deallocate')==2 and 'deallocate(mass' not in code


def test_second_output_can_be_selected_without_first_output():
    code,selection,_=prune(SOURCE,1);ops=Ops();namespace={'ttnn':ops};exec(code,namespace)
    assert selection==[1] and namespace['_main']([5])==[25] and ops.calls==['multiply']


def test_unknown_side_effect_rejected():
    with pytest.raises(AssertionError):prune(SOURCE.replace('    return [force, discarded]','    side_effect()\n    return [force, discarded]'))
