"""Strict original C++ frame replay from each actually recorded native input.

Checks the same inputs for intermediate forces, while a separate free-running
shadow audit measures trajectory drift. No reference state feeds NPU physics.
"""
import ast
import inspect
from pathlib import Path
import textwrap

from . import decplm_tgs_connected as original
from .decplm_parameter_world import digest
from .storage import DATA,read_json,write_json


def run():
    tree=ast.parse(textwrap.dedent(inspect.getsource(original.compare)))
    resets=0
    class SameInput(ast.NodeTransformer):
        def visit_Constant(self,node):
            if node.value=='validation.json':return ast.copy_location(ast.Constant('same-state-validation.json'),node)
            return node
        def visit_If(self,node):
            nonlocal resets
            node=self.generic_visit(node)
            if (isinstance(node.test,ast.Compare) and isinstance(node.test.left,ast.Name)
                    and node.test.left.id=='shadow_position' and isinstance(node.test.ops[0],ast.Is)):
                node.test=ast.Constant(True);resets+=1
            return node
    tree=SameInput().visit(tree);ast.fix_missing_locations(tree)
    if resets!=1:raise RuntimeError('Original shadow initialization changed')
    namespace=dict(original.__dict__);exec(compile(tree,'<same-native-input-cpp-replay>','exec'),namespace)
    path=DATA/'decplm/tgs-island/connected/same-state-validation.json'
    if path.exists():raise FileExistsError('Preserve previous same-state C++ replay')
    try:return namespace['compare']()
    finally:
        report=read_json(path,{})
        report.update(continuous_native_original_scene_physics_verified=False,
            independent_native_frame_replay_verified=bool(report.get('passed')),
            audit_source_sha256=digest(__file__),original_template_source_sha256=digest(Path(original.__file__)),
            scope='All eight actual native frames replayed independently from their actual inputs, preserving source patch cache; all original numerical assertions unchanged; combine with a separate free-running trajectory audit')
        write_json(path,report)


if __name__=='__main__':run()
