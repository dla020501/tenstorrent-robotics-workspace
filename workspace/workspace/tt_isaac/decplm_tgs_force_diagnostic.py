"""Measure all continuous-shadow force discrepancies without granting proof.

All original geometry, controller, velocity, pose and momentum assertions remain.
The force assertion is measured instead of raised so later steps can be examined.
The original failed validation report remains untouched; this report cannot pass.
"""
import ast
import inspect
from pathlib import Path
import textwrap

import numpy as np

from . import decplm_tgs_connected as original
from .decplm_parameter_world import digest
from .storage import DATA,read_json,write_json


def run():
    records=[];stage_records=[]
    def measure_stage(name,actual,expected,rtol,atol):
        actual=np.asarray(actual,dtype=np.float64);expected=np.asarray(expected,dtype=np.float64)
        error=abs(actual-expected)
        stage_records.append(dict(name=name,component_gate_passed=bool(np.all(error<=atol+rtol*abs(expected))),
            maximum_error=float(error.max())))
    def measure(actual,expected,rtol,atol):
        actual=np.asarray(actual,dtype=np.float64);expected=np.asarray(expected,dtype=np.float64)
        delta=actual-expected;norm=np.linalg.norm(delta,axis=1);scale=np.linalg.norm(expected,axis=1)
        component_ok=abs(delta)<=atol+rtol*abs(expected)
        records.append(dict(step=len(records),component_gate_passed=bool(component_ok.all()),
            max_component_error_N=float(abs(delta).max()),max_vector_error_N=float(norm.max()),
            max_vector_scaled_error=float(np.max(norm/(atol+rtol*scale))),
            failing_components=np.argwhere(~component_ok).tolist(),
            error_vectors=delta.tolist(),expected_force_vectors=expected.tolist()))
    tree=ast.parse(textwrap.dedent(inspect.getsource(original.compare)))
    changed=0;stage_changes=0
    class Diagnostic(ast.NodeTransformer):
        def visit_Constant(self,node):
            if node.value=='validation.json':return ast.copy_location(ast.Constant('force-diagnostic.json'),node)
            return node
        def visit_Call(self,node):
            nonlocal changed,stage_changes
            node=self.generic_visit(node)
            if (isinstance(node.func,ast.Attribute) and node.func.attr=='assert_allclose' and node.args
                    and isinstance(node.args[0],ast.Subscript) and isinstance(node.args[0].slice,ast.Constant)
                    and node.args[0].slice.value=='contact_body_force'):
                node.func=ast.Name(id='_measure_force',ctx=ast.Load());changed+=1
            elif (isinstance(node.func,ast.Attribute) and node.func.attr=='assert_allclose' and node.args
                    and isinstance(node.args[0],ast.Subscript) and isinstance(node.args[0].slice,ast.Constant)
                    and node.args[0].slice.value in ('frame.initial_smooth','ctrl','qM','xfrc_applied')):
                label=node.args[0].slice.value;node.func=ast.Name(id='_measure_stage',ctx=ast.Load())
                node.args.insert(0,ast.Constant(label));stage_changes+=1
            if (isinstance(node.func,ast.Attribute) and node.func.attr=='update'
                    and any(k.arg=='continuous_native_original_scene_physics_verified' for k in node.keywords)):
                for k in node.keywords:
                    if k.arg in ('passed','continuous_native_original_scene_physics_verified'):k.value=ast.Constant(False)
                    if k.arg=='state':k.value=ast.Constant('diagnostic_recorded')
            return node
    tree=Diagnostic().visit(tree);ast.fix_missing_locations(tree)
    if changed!=1 or stage_changes!=4:raise RuntimeError('Original intermediate assertions changed; refuse partial diagnostic')
    namespace={**original.__dict__,'_measure_force':measure,'_measure_stage':measure_stage}
    exec(compile(tree,'<continuous-shadow-force-diagnostic>','exec'),namespace)
    path=DATA/'decplm/tgs-island/connected/force-diagnostic.json'
    if path.exists():raise FileExistsError('Preserve previous force discrepancy evidence')
    try:return namespace['compare']()
    finally:
        report=read_json(path,{})
        report.update(passed=False,continuous_native_original_scene_physics_verified=False,
            free_running_state_comparison_verified=bool(report.get('state')=='diagnostic_recorded'
                and len(report.get('steps',[]))==8 and all(s['passed'] for s in report['steps'])),
            force_records=records,diagnostic_source_sha256=digest(__file__),
            stage_records=stage_records,
            original_audit_source_sha256=digest(Path(original.__file__)),
            scope='Diagnostic only: same continuously advanced C++ shadow; intermediate force/control/mass/wrench discrepancies between two different states measured; original pose/velocity and momentum assertions retained; no runtime/task proof')
        write_json(path,report)


if __name__=='__main__':run()
