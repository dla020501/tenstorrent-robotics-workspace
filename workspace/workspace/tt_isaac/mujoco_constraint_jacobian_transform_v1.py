"""Fuse contact Jacobian arithmetic and recompute retained tensor lifetimes."""
import ast,inspect,linecache,re
from pathlib import Path
from .storage import ROOT

def install(program):
 from .mujoco_constraint_weight_lookup_transform_v1 import install as previous
 from .mujoco_com_pos_gather_transform_v2 import transform
 from .mujoco_constraint_jacobian_runtime_v1 import jacobian
 from .generated_runtime import freeze_static_slice_indices
 import ttnn
 previous(program)
 kernel=(ROOT/'tt_isaac/kernels/mujoco_constraint_jacobian_reader_v1.cpp').read_text()
 for file,pattern in [('mujoco_constraint_root_com_reader_v1.cpp',r'roots\[118\]=\{[^}]+\}'),('mujoco_constraint_ancestry_reader_v1.cpp',r'masks\[118\]\[2\]=\{.*?\};')]:
  expected=re.search(pattern,(ROOT/'tt_isaac/kernels'/file).read_text(),re.S).group(0);assert expected in kernel
 source=inspect.getsource(program.module._main)
 # The generic pruning pass discovers every argument dependency before relocation.
 tree,counts=transform(source,[dict(target='ttnn_reshape_157',source='[activation_2,activation_3,activation_5,activation_6,activation_12,ttnn_typecast_118]',indices=[])])
 for n in ast.walk(tree):
  if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='static_gather':n.func.id='contact_jacobian';n.args=n.args[0].elts
 source=ast.unparse(tree)+'\n';filename=program.module.__file__+'::jacobian_v1';linecache.cache[filename]=(len(source),None,source.splitlines(keepends=True),filename)
 program.module.contact_jacobian=jacobian;exec(compile(source,filename,'exec'),program.module.__dict__);program.module.static_slices_frozen=False;freeze_static_slice_indices(program.module,ttnn);return counts
