"""Fuse inertia rotation/translation after the proven static gather transformation."""
import ast,inspect,linecache

def install(program):
 from .mujoco_com_pos_gather_transform_v2 import install as previous,transform
 from .mujoco_com_inertia_runtime_v1 import inertia
 from .generated_runtime import freeze_static_slice_indices
 import ttnn
 previous(program);source=inspect.getsource(program.module._main)
 tree,counts=transform(source,[dict(target='ttnn_concat_11',source='[activation_0,activation_4,ttnn_concat_2,activation_1,ttnn_subtract_0]',indices=[])])
 for n in ast.walk(tree):
  if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='static_gather' and isinstance(n.args[0],ast.List):n.func.id='spatial_inertia';n.args=n.args[0].elts
 source=ast.unparse(tree)+'\n';filename=program.module.__file__+'::inertia_v1';linecache.cache[filename]=(len(source),None,source.splitlines(keepends=True),filename)
 program.module.spatial_inertia=inertia;exec(compile(source,filename,'exec'),program.module.__dict__);program.module.static_slices_frozen=False;freeze_static_slice_indices(program.module,ttnn);return counts
