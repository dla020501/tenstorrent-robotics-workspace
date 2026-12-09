"""Fuse inertia rotation/translation after the proven static gather transformation."""
import ast,inspect,linecache

def install(program):
 from .mujoco_velocity_gather_transform_v1 import install as previous,transform
 from .mujoco_velocity_body_force_runtime_v1 import body_force
 from .generated_runtime import freeze_static_slice_indices
 import ttnn
 previous(program);source=inspect.getsource(program.module._main)
 tree,counts=transform(source,[dict(target='ttnn_add_297',source='[activation_2,ttnn_reshape_100,ttnn_reshape_174]',indices=[])])
 for n in ast.walk(tree):
  if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='static_gather' and isinstance(n.args[0],ast.List):n.func.id='body_force';n.args=n.args[0].elts
 source=ast.unparse(tree)+'\n';filename=program.module.__file__+'::body_force_v1';linecache.cache[filename]=(len(source),None,source.splitlines(keepends=True),filename)
 program.module.body_force=body_force;exec(compile(source,filename,'exec'),program.module.__dict__);program.module.static_slices_frozen=False;freeze_static_slice_indices(program.module,ttnn);return counts
